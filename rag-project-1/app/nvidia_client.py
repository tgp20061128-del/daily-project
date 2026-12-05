"""NVIDIA NIM chat client backed by the Secure Vault credential.

The API key lives ONLY in the registered connection
``custom.nvidia`` and is never readable here:
``dynamic_credentials`` places a surrogate where NVIDIA reads the
key (Bearer header), and Muse swaps in the real credential only
on an approved request to a registered host. This module never
stores, logs or prints the key.

NOTE: the ``custom.nvidia`` connection does not exist yet (only
``custom.groq``, ``custom.zhipu``, ``custom.gemini`` and
``custom.siliconflow`` are registered as of 2026-12-01). Create it
the same way ``custom.groq`` was created -- user signs up at
build.nvidia.com, creates a key (no credit card), and enters it via
the secure card -- before any live call. Until then only the
fake-transport tests in ``tests/test_nvidia_client.py`` exercise
this module.

Interface matches ``app.generate.OpenAICompatibleClient.chat`` (a
``chat(messages) -> str`` method), so it can be injected wherever
that client is used: answer generation (``generate_answer``) and the
real RAGAS judge (``LLMJudge``). Endpoint is NVIDIA's OpenAI
compatible one, so the request/response shape is the same as Groq's:
POST ``/v1/chat/completions`` with ``model`` / ``messages`` /
``temperature`` / ``max_tokens``, and the answer is
``choices[0].message.content``. Calls are sequential with a delay
between them: the free tier is reported at ~40 requests/minute
(and ~1,000 requests/day), so ``delay`` defaults to 2.0s (same as
Groq/SiliconFlow -- 1.5s would already respect 40 RPM, 2.0s leaves
headroom), and a 429 is retried up to ``max_retries`` times with
bounded exponential backoff. An empty or null answer body raises
LLMError instead of returning ``""``. HTTP errors raise
:class:`app.generate.LLMError`; the message never contains the key.

Model: ``meta/llama-3.1-70b-instruct`` -- a 70B instruct model,
much stronger as a judge than the 8B-class free models, and listed
as free to prototype on build.nvidia.com (up to 40 RPM, 131K
context, 16K max output). Pass ``model=`` (or ``--model`` on the
eval driver) to switch, e.g. ``nvidia/llama-3.1-nemotron-70b-instruct``
if the Meta model ever leaves the free tier. Cost check for the
full run: 3 LLM calls per scored item x 80 items = 240 calls, well
under the ~1,000/day free quota; a 10-item smoke test costs 30.

Reasoning control: NVIDIA NIM documents ``reasoning_effort`` only
for its reasoning models (DeepSeek-V4, Inkling, MiniMax M3.1 Flash
-- values low/high/max, "none" to disable). Llama 3.1 70B Instruct
is NOT a reasoning model: it has no thinking switch, so this client
does NOT send ``reasoning_effort`` at all, whatever the driver is
told. It keeps the parameter in the constructor (same shape as
``VaultGroqClient`` / ``VaultSiliconFlowClient``) so the eval
driver's ``--reasoning-effort`` keeps working unchanged -- the
value is simply ignored. If ``--model`` is ever switched to a
reasoning model, that is a separate decision: the client would need
to send the field for that model only.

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

NVIDIA_HOST = "integrate.api.nvidia.com"
NVIDIA_URL = f"https://{NVIDIA_HOST}/v1/chat/completions"
DEFAULT_MODEL = "meta/llama-3.1-70b-instruct"
BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
_LABEL = "NVIDIA"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any) -> NoReturn:
        raise RuntimeError("redirect refused, verify the endpoint")


class VaultNvidiaClient:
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
        # Accepted but NEVER sent: the default model (Llama 3.1 70B
        # Instruct) is not a reasoning model, and NIM documents
        # reasoning_effort only for reasoning models (DeepSeek-V4,
        # Inkling, MiniMax M3.1 Flash). Keeping the parameter only
        # preserves the shared constructor shape with the other
        # vault clients.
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

        ``reasoning_effort`` is accepted by the constructor but never
        sent: the default model is not a reasoning model.
        """
        payload_dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            # 4096, not 1024: a small cap can leave the answer body
            # empty on models whose reasoning tokens (if any) count
            # toward the output budget.
            "max_tokens": max_tokens,
        }
        payload = json.dumps(payload_dict).encode("utf-8")
        request = urllib.request.Request(
            NVIDIA_URL, data=payload,
            headers={"Content-Type": "application/json",
                     "User-Agent": BROWSER_UA}, method="POST")
        add_surrogate_to_request(request, "custom.nvidia", allowed_hosts=[NVIDIA_HOST])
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
            raise LLMEmptyAnswerError(f"{_LABEL} 返回空答案：请重试。")
        return str(content).strip()
