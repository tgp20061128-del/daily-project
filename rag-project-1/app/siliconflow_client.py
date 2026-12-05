"""SiliconFlow chat client backed by the Secure Vault credential.

The API key lives ONLY in the registered connection
``custom.siliconflow`` and is never readable here:
``dynamic_credentials`` places a surrogate where SiliconFlow reads
the key (Bearer header), and Muse swaps in the real credential only
on an approved request to a registered host. This module never
stores, logs or prints the key.

NOTE: the ``custom.siliconflow`` connection does not exist yet (only
``custom.groq``, ``custom.zhipu``, ``custom.gemini`` and
``custom.cerebras`` are registered as of 2026-12-01). Create it the
same way ``custom.groq`` was created -- user signs up at
siliconflow.cn, creates a key, and enters it via the secure card --
before any live call. Until then only the fake-transport tests in
``tests/test_siliconflow_client.py`` exercise this module.

Interface matches ``app.generate.OpenAICompatibleClient.chat`` (a
``chat(messages) -> str`` method), so it can be injected wherever
that client is used: answer generation (``generate_answer``) and the
real RAGAS judge (``LLMJudge``). Endpoint is SiliconFlow's OpenAI
compatible one, so the request/response shape is the same as Groq's:
POST ``/v1/chat/completions`` with ``model`` / ``messages`` /
``temperature`` / ``max_tokens``, and the answer is
``choices[0].message.content``. Calls are sequential with a delay
between them: the free tier is reported at 30 requests/minute, so
``delay`` defaults to 2.0s (same as Groq), and a 429 is retried up
to ``max_retries`` times with bounded exponential backoff. An empty
or null answer body raises LLMError instead of returning ``""``:
Qwen3 thinks by default and its thinking tokens count toward the
output budget, and a small cap can leave the answer empty. HTTP
errors raise :class:`app.generate.LLMError`; the message never
contains the key.

Model: ``Qwen/Qwen3-8B`` -- a permanently free model on
SiliconFlow, so this is the default used to prove the route works.
Pass ``model=`` (or ``--model`` on the eval driver) to switch to a
stronger model later, e.g. ``deepseek-ai/DeepSeek-V3`` /
``deepseek-ai/DeepSeek-R1`` on the $200 trial credits, or
``Qwen/Qwen3-32B``. The free models are small (8B class), so expect
weaker judging than gpt-oss-120b / gemini-2.5-flash -- the smoke test
is the check, not the assumption.

Platform note: SiliconFlow runs two platforms, siliconflow.com
(international) and siliconflow.cn (China), with separate keys.
This client uses the ``.cn`` endpoint
(``api.siliconflow.cn``); the key must be issued on siliconflow.cn
-- a ``.com`` key will not authenticate here.

Thinking control: SiliconFlow does NOT honour the standard
``reasoning_effort`` field -- a third-party measurement
(docs.dignite.com, 2026) found it ignored on Qwen3 there, and
SiliconFlow's own chat-completions reference documents its own
top-level controls instead: ``enable_thinking`` (boolean, default
true; Qwen3-8B is in the supported list) and ``thinking_budget``
(integer, default 4096, range 128-32768). This client therefore
does NOT send ``reasoning_effort`` at all. It keeps the parameter
in the constructor (same shape as ``VaultGroqClient`` /
``VaultGeminiClient`` / ``VaultCerebrasClient``) and translates it
to SiliconFlow's own switch, so the eval driver's
``--reasoning-effort`` keeps working unchanged:
``"low"`` sends ``enable_thinking: false`` (thinking off -- the
fast, deterministic mode the judge wants, and the same role
reasoning_effort="low" played for gpt-oss-120b); ``"medium"`` /
``"high"`` send ``enable_thinking: true`` (thinking on, the server
default); ``None`` sends neither field and lets the server decide.
``thinking_budget`` is not sent: the default 4096 is enough for the
short judge answers once thinking is off, and capping it is a
separate decision for later.

Two transport lessons carried over from the Groq client:
- Requests carry a browser User-Agent (Groq sits behind Cloudflare
  and 403s the default Python-urllib User-Agent as a bad browser
  signature; the same header is kept here defensively).
- Do NOT force IPv4 resolution: the egress proxy's IPv4 path hangs
  intermittently from this VM, and forcing IPv4 stalls the tunnel.
  The proxy host resolves normally.
"""
import http.client
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any, NoReturn, Optional

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request, read_json_response

from app.generate import (
    LLMConnectionError,
    LLMEmptyAnswerError,
    LLMError,
    LLMHTTPError,
    LLMResponseFormatError,
)

SILICONFLOW_HOST = "api.siliconflow.cn"
SILICONFLOW_URL = f"https://{SILICONFLOW_HOST}/v1/chat/completions"
DEFAULT_MODEL = "Qwen/Qwen3-8B"
BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
_LABEL = "SiliconFlow"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any) -> NoReturn:
        raise RuntimeError("redirect refused, verify the endpoint")


class VaultSiliconFlowClient:
    """chat(messages) -> str, credential from the Secure Vault.

    HTTP 429 is retried with bounded exponential backoff (default 3
    retries: waits 2s, 4s, 8s, capped at 30s; a Retry-After header,
    when present, wins within the same cap) instead of failing at
    once.
    """

    def __init__(self, model: str = DEFAULT_MODEL, timeout: int = 180, delay: float = 2.0,
                 max_retries: int = 3, backoff_base: float = 2.0, backoff_cap: float = 30.0,
                 reasoning_effort: Optional[str] = None) -> None:
        self.model = model
        self.timeout = timeout
        self.delay = delay
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        # Translated to SiliconFlow's own switch in chat(), NOT sent
        # as reasoning_effort (SiliconFlow ignores that field):
        # "low" -> enable_thinking False (thinking off); "medium" /
        # "high" -> enable_thinking True (thinking on, server
        # default); None -> send neither field.
        self.reasoning_effort = reasoning_effort

    def _retry_wait(self, error: urllib.error.HTTPError, attempt: int) -> float:
        """Seconds to wait before retry ``attempt`` (0-based) after a 429."""
        retry_after = None
        try:
            retry_after = error.headers.get("Retry-After") if error.headers else None
        except (AttributeError, TypeError):
            # headers is None, or not a mapping with .get: no
            # Retry-After to honour, fall back to the backoff table.
            retry_after = None
        if retry_after is not None:
            try:
                wait = float(retry_after)
            except (TypeError, ValueError):
                wait = None
            if wait is not None:
                return min(max(wait, 0.0), self.backoff_cap)
        return min(self.backoff_base * (2 ** attempt), self.backoff_cap)

    def chat(self, messages: list, temperature: int = 0, max_tokens: int = 4096) -> str:
        if self.delay > 0:
            time.sleep(self.delay)
        request = self._build_request(messages, temperature, max_tokens)
        body = self._post_with_retries(request)
        return self._extract_content(body)

    def _build_request(self, messages: list, temperature: int, max_tokens: int) -> urllib.request.Request:
        """POST request for one chat call (payload + headers + surrogate).

        ``reasoning_effort`` is translated, not sent verbatim:
        "low" -> enable_thinking False; "medium"/"high" ->
        enable_thinking True; None -> send neither field.
        """
        payload_dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            # 4096, not 1024: thinking tokens count toward the output
            # budget, and a small cap can leave the answer body empty.
            "max_tokens": max_tokens,
        }
        if self.reasoning_effort == "low":
            payload_dict["enable_thinking"] = False
        elif self.reasoning_effort in ("medium", "high"):
            payload_dict["enable_thinking"] = True
        payload = json.dumps(payload_dict).encode("utf-8")
        request = urllib.request.Request(
            SILICONFLOW_URL, data=payload,
            headers={"Content-Type": "application/json",
                     "User-Agent": BROWSER_UA}, method="POST")
        add_surrogate_to_request(request, "custom.siliconflow", allowed_hosts=[SILICONFLOW_HOST])
        return request

    def _post_with_retries(self, request: urllib.request.Request) -> dict:
        """POST once, retrying 429s; returns the parsed JSON body."""
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.build_opener(NoRedirect()).open(request, timeout=self.timeout) as resp:
                    return read_json_response(resp)
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < self.max_retries:
                    time.sleep(self._retry_wait(e, attempt))
                    continue
                detail = e.read().decode("utf-8", errors="replace")[:300]
                raise LLMHTTPError(f"{_LABEL} 接口返回 HTTP {e.code}：{detail}",
                                   status_code=e.code) from e
            except (urllib.error.URLError, TimeoutError,
                    http.client.HTTPException, OSError) as e:
                # RemoteDisconnected etc. escape urllib unwrapped: do_open
                # only wraps h.request(), not getresponse(), so a dropped
                # connection surfaces as http.client.RemoteDisconnected
                # (an OSError/HTTPException, not URLError). Convert it
                # to LLMConnectionError so the eval driver counts it as
                # one item error instead of the whole run dying on item 1.
                raise LLMConnectionError(f"{_LABEL} 接口连接失败：{e}") from e
        # Unreachable: the last attempt raises instead of continuing.
        raise LLMHTTPError(f"{_LABEL} 接口返回 HTTP 429：重试次数已用完。", status_code=429)

    def _extract_content(self, body: dict) -> str:
        """Answer text from a parsed response body (empty -> error)."""
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMResponseFormatError(f"{_LABEL} 接口返回格式异常：缺少 choices[0].message.content。") from e
        if content is None or not str(content).strip():
            raise LLMEmptyAnswerError(f"{_LABEL} 返回空答案：可能是思考 token 占满了输出预算，请重试。")
        return str(content).strip()
