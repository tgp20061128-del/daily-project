"""异步 HTTP 客户端与并发批量运行器（Day 10：asyncio 基础 + 异步 HTTP 请求）。

为什么需要异步：评测要对 80 道题各调几次 LLM，同步写法是一道一道等，
网络等待的时间全浪费了；异步写法是——一道题等响应时，事件循环先去
发下一道题的请求，所有请求“同时在等”，总耗时接近最慢的那一道，而
不是 80 道之和。

async/await 是怎么让出控制权的：
- ``async def`` 定义的协程在 ``await`` 处暂停，把控制权交还给事件
  循环；循环去跑其他就绪的协程，等被 await 的操作完成后再回来继续。
- 所以 ``await`` 只暂停当前这一条协程，不会卡住整个线程——这就是
  异步并发和多线程的区别：单线程内协作式切换，没有锁的烦恼；但一个
  阻塞调用（比如 ``time.sleep``）会卡住整个循环，异步代码里必须用
  ``asyncio.sleep``。
- ``asyncio.Semaphore`` 限流：同时最多 N 个协程进入临界区（这里是
  同时最多 N 个在途请求），第 N+1 个在 ``async with sem`` 处等着，
  有空位才放行——免费档 30 次/分钟的限流就靠它兜底。
- ``asyncio.gather`` 的坑：默认一个任务抛异常，gather 立刻把异常
  抛给调用者，其余任务的结果就丢了；这里不用它本身的
  ``return_exceptions``，而是每个任务单独 try/except 包成
  BatchResult——失败只记在自己的格子里，整批按原顺序返回，一个
  失败拖不垮整批。

同步版的对应物：``app.generate.OpenAICompatibleClient``（同步
urllib）和 ``app.groq_client.VaultGroqClient``（同步 urllib +
@retry）。异步版复用同样的错误分类思路：只重试 429 和断连，
403/404 立即报；HTTP 错误带 status_code；断连转
LLMConnectionError；空答案是 LLMEmptyAnswerError——因为推理
token 可能占满输出预算（2026-12-01 的教训）。同步客户端和评测
流程一个字没动，只新增这个异步模块；评测主流程仍走同步，不改
K15 评测策略。
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Coroutine, Protocol, Sequence

import httpx

from app.contexts import sanitized_no_proxy, temporary_env

from app.generate import (
    LLMConfig,
    LLMConnectionError,
    LLMEmptyAnswerError,
    LLMHTTPError,
    LLMNotConfiguredError,
    LLMResponseFormatError,
)

logger = logging.getLogger(__name__)

# 和 groq_client.py 同一个浏览器 User-Agent：Groq 背后是 Cloudflare，
# 默认的 Python-urllib UA 会被当成坏浏览器签名直接 403（1010）。
BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


class AsyncChat(Protocol):
    """Any async client with ``.achat(messages) -> str``."""

    async def achat(self, messages: list[dict[str, str]]) -> str: ...


@dataclass
class BatchResult:
    """One item of a concurrent batch: success carries ``value``,
    failure carries ``error``; ``ok`` tells which. Results stay in
    input order, so index i of the output matches input i."""

    ok: bool
    value: Any = None
    error: BaseException | None = None


class AsyncChatClient:
    """Async OpenAI-compatible ``/chat/completions`` client (httpx).

    Mirrors ``app.generate.OpenAICompatibleClient``: same payload
    (model / messages / temperature 0 / max_tokens 4096), same
    Bearer auth, same error mapping — only the transport is async.
    Retries 429 (Retry-After wins) and dropped connections with
    bounded exponential backoff; 403/404 and other HTTP errors
    raise immediately. Pass ``transport`` (e.g. httpx.MockTransport)
    in tests to fake the endpoint without network; pass ``client``
    to reuse a pre-built httpx.AsyncClient (then it is not closed
    by aclose()).
    """

    def __init__(
        self,
        config: LLMConfig | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_base: float = 2.0,
        backoff_cap: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config or LLMConfig()
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            # httpx parses NO_PROXY at construction and chokes on
            # unbracketed IPv6 entries in this sandbox; sanitize
            # only for construction, restore env after (Day 11/13).
            clean = sanitized_no_proxy()
            with temporary_env(NO_PROXY=clean, no_proxy=clean):
                self._client = httpx.AsyncClient(
                    transport=transport,
                    timeout=timeout,
                    headers={
                        "Content-Type": "application/json",
                        "User-Agent": BROWSER_UA,
                    },
                )

    async def __aenter__(self) -> "AsyncChatClient":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the owned httpx client; a no-op for an injected one."""
        if self._owns_client:
            await self._client.aclose()

    async def achat(
        self, messages: list[dict[str, str]], temperature: int = 0, max_tokens: int = 4096
    ) -> str:
        cfg = self.config
        if not cfg.configured:
            raise LLMNotConfiguredError("LLM 未配置：请在 .env 配好 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL。")
        payload = {
            "model": cfg.model,
            "messages": messages,
            "temperature": temperature,
            # 4096, not 1024: GLM-style thinking models spend output
            # budget on reasoning tokens, and a 1024 cap can leave
            # the answer body empty (seen in the 2026-11-28 true
            # RAGAS run: 2 empty answers).
            "max_tokens": max_tokens,
        }
        body = await self._post_with_retries(payload)
        return self._extract_content(body)

    def _retry_wait_429(self, resp: httpx.Response, attempt: int) -> float:
        """Seconds to wait before retry ``attempt`` (0-based) after a 429."""
        retry_after = resp.headers.get("Retry-After")
        if retry_after is not None:
            try:
                wait = float(retry_after)
            except (TypeError, ValueError):
                wait = None
            if wait is not None:
                return min(max(wait, 0.0), self.backoff_cap)
        return min(self.backoff_base * (2 ** attempt), self.backoff_cap)

    def _retry_wait_transport(self, exc: BaseException, attempt: int) -> float:
        """Wait after a dropped connection: plain exponential backoff."""
        return min(self.backoff_base * (2 ** attempt), self.backoff_cap)

    async def _post_with_retries(self, payload: dict) -> dict:
        """POST once, retrying 429s and dropped connections.

        错误分类和同步版（groq_client._post_with_retries）一致：只重试
        429 和断连；403/404 这类重试也没用，直接报。次数用完后，429
        转 LLMHTTPError（带 status_code=429），断连转
        LLMConnectionError。``asyncio.sleep`` 而不是 ``time.sleep``——
        后者会卡住整个事件循环，所有并发任务一起停。
        """
        cfg = self.config
        url = f"{cfg.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {cfg.api_key}"}
        last_error: httpx.TransportError | httpx.Response | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.post(url, json=payload, headers=headers)
            except httpx.TransportError as exc:
                # 断连 / 超时（ConnectError、ReadTimeout、RemoteProtocolError
                # 等都是 TransportError 的子类）：值得重试。
                last_error = exc
                if attempt < self.max_retries:
                    wait = self._retry_wait_transport(exc, attempt)
                    logger.warning("LLM 调用失败（%s），第 %d/%d 次重试，%.1f 秒后重试",
                                   exc, attempt + 1, self.max_retries, wait)
                    await asyncio.sleep(wait)
                    continue
                break
            except httpx.RequestError as exc:
                # 非传输类的请求错误（比如 URL 非法）：不是重试能解决的，
                # 请求根本没发出去，直接转连接错误。
                raise LLMConnectionError(f"LLM 接口连接失败：{exc}") from exc
            if resp.status_code == 429:
                last_error = resp
                if attempt < self.max_retries:
                    wait = self._retry_wait_429(resp, attempt)
                    logger.warning("LLM 接口限流（429），第 %d/%d 次重试，%.1f 秒后重试",
                                   attempt + 1, self.max_retries, wait)
                    await asyncio.sleep(wait)
                    continue
                break
            if resp.status_code >= 400:
                detail = resp.content.decode("utf-8", errors="replace")[:300]
                raise LLMHTTPError(
                    f"LLM 接口返回 HTTP {resp.status_code}：{detail}",
                    status_code=resp.status_code,
                )
            try:
                return resp.json()
            except ValueError as exc:
                raise LLMResponseFormatError("LLM 接口返回格式异常：响应不是合法 JSON。") from exc
        # 次数用完：把最后一次失败按类型转出去，不吞、不换类型。
        if isinstance(last_error, httpx.Response):
            detail = last_error.content.decode("utf-8", errors="replace")[:300]
            raise LLMHTTPError(f"LLM 接口返回 HTTP 429：{detail}", status_code=429)
        raise LLMConnectionError(f"LLM 接口连接失败：{last_error}") from last_error

    @staticmethod
    def _extract_content(body: dict) -> str:
        """Answer text from a parsed response body (empty -> error)."""
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMResponseFormatError("LLM 接口返回格式异常：缺少 choices[0].message.content。") from e
        if content is None or not str(content).strip():
            # 空白答案也是失败：推理 token 可能占满了输出预算，
            # 评测里空字符串不能算一条已评分的答案。
            raise LLMEmptyAnswerError("LLM 返回空答案：content 为空，可能是推理 token 占满了输出预算。")
        return str(content).strip()


async def run_concurrent(
    coros: Sequence[Coroutine[Any, Any, Any]],
    *,
    limit: int = 5,
) -> list[BatchResult]:
    """Run coroutines concurrently with a cap, in input order.

    - ``limit`` 是同时在途的上限：Semaphore 满了，后来的协程在
      ``async with sem`` 处等着，有空位才放行。
    - 每个任务单独 try/except 包成 BatchResult：失败只记在自己的
      格子里（``ok=False`` + ``error``），其余任务照常跑完，整批
      按原顺序返回——一个失败拖不垮整批。
    - 只抓 ``Exception``：``CancelledError`` 是 BaseException，会继
      续向上传播，外层取消整个批次时不会被悄悄吞掉。
    - 空输入返回 ``[]``；``limit < 1`` 立即 ``ValueError``。
    """
    if limit < 1:
        raise ValueError(f"limit 至少为 1，收到 {limit}。")
    sem = asyncio.Semaphore(limit)

    async def _guarded(coro: Coroutine[Any, Any, Any]) -> BatchResult:
        async with sem:
            try:
                return BatchResult(ok=True, value=await coro)
            except Exception as exc:  # noqa: BLE001 — per-item capture by design
                return BatchResult(ok=False, error=exc)

    return list(await asyncio.gather(*(_guarded(c) for c in coros)))


async def achat_many(
    client: AsyncChat,
    messages_list: Sequence[list[dict[str, str]]],
    *,
    limit: int = 5,
) -> list[BatchResult]:
    """Batch-generate answers for many independent message lists.

    每条消息互不依赖，所以可以并发；``limit`` 限制同时在途的请求数。
    返回和输入一一对应的 BatchResult（顺序不变，失败的格子里有 error）。
    """
    return await run_concurrent(
        [client.achat(messages) for messages in messages_list],
        limit=limit,
    )


async def _demo() -> int:
    """演示入口：并发跑几道题，证明并发真的跑起来了。

    用法（项目根目录）：python -m app.async_client
    需要 .env 配好 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL；没配好
    只打印提示，不发请求。
    """
    cfg = LLMConfig()
    if not cfg.configured:
        print("LLM 未配置：请在 .env 配好 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL。")
        return 0
    questions = [
        "用一句话介绍 Python 的装饰器。",
        "用一句话介绍 Python 的生成器。",
        "用一句话介绍 asyncio 的事件循环。",
    ]
    messages_list = [[{"role": "user", "content": q}] for q in questions]
    async with AsyncChatClient(cfg) as client:
        results = await achat_many(client, messages_list, limit=3)
    for question, result in zip(questions, results):
        if result.ok:
            print(f"Q: {question}\nA: {result.value}\n")
        else:
            print(f"Q: {question}\n失败：{result.error!r}\n")
    failed = sum(1 for r in results if not r.ok)
    print(f"完成：{len(results) - failed}/{len(results)} 成功。")
    return 0


if __name__ == "__main__":
    asyncio.run(_demo())
