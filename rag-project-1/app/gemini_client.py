"""Gemini chat client backed by the Secure Vault credential.

The API key lives ONLY in the registered connection ``custom.gemini``
and is never readable here: ``dynamic_credentials`` places a surrogate
where Gemini reads the key (Bearer header), and Muse swaps in the real
credential only on an approved request to a registered host. This
module never stores, logs or prints the key.

NOTE: the ``custom.gemini`` connection does not exist yet (only
``custom.groq`` and ``custom.zhipu`` are registered as of 2026-12-01).
Create it the same way ``custom.groq`` was created -- user signs up
at Google AI Studio, creates a key, and enters it via the secure
card -- before any live call. Until then only the fake-transport
tests in ``tests/test_gemini_client.py`` exercise this module.

Interface matches ``app.generate.OpenAICompatibleClient.chat`` (a
``chat(messages) -> str`` method), so it can be injected wherever
that client is used: answer generation (``generate_answer``) and the
real RAGAS judge (``LLMJudge``). Endpoint is Google's OpenAI
compatible one, so the request/response shape is the same as Groq's:
POST ``/v1beta/openai/chat/completions`` with ``model`` /
``messages`` / ``temperature`` / ``max_tokens``, and the answer is
``choices[0].message.content``. Calls are sequential with a delay
between them: the free tier allows 15 requests/minute on
gemini-2.5-flash, so ``delay`` defaults to 4.0s (15 calls/minute at
most), and a 429 is retried up to ``max_retries`` times with bounded
exponential backoff. An empty or null answer body raises LLMError
instead of returning ``""``: Gemini thinking tokens count toward
the output budget, and a small cap can leave the answer empty.
HTTP errors raise :class:`app.generate.LLMError`; the message never
contains the key.

Thinking control: the OpenAI-compatible endpoint has NO documented
field for a raw token budget (``thinking_budget`` / ``thinking_config``
in the request body). Google's own OpenAI-compatibility docs say
thinking is controlled with ``reasoning_effort`` ("low" / "medium" /
"high" / "none"), which maps to ``thinkingConfig.thinkingBudget`` on
Gemini 2.5 models (low = 1024, medium = 8192, high = 24576 tokens).
``reasoning_effort`` is therefore the parameter this client exposes
(mirroring ``VaultGroqClient``); ``None`` means do not send the
field and let the server use its default. The ``extra_body`` form
``{"google": {"thinking_config": {"thinking_budget": N}}}`` is only
documented for Vertex AI endpoints, not for this AI Studio
endpoint, so it is deliberately NOT sent here.

Two transport lessons carried over from the Groq client:
- Requests carry a browser User-Agent (Groq sits behind Cloudflare
  and 403s the default Python-urllib User-Agent as a bad browser
  signature; Gemini's endpoint is also fronted by Google's edge,
  so the same header is kept).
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

GEMINI_HOST = "generativelanguage.googleapis.com"
GEMINI_URL = f"https://{GEMINI_HOST}/v1beta/openai/chat/completions"
DEFAULT_MODEL = "gemini-2.5-flash"
BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
_LABEL = "Gemini"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any) -> NoReturn:
        raise RuntimeError("redirect refused, verify the endpoint")


class VaultGeminiClient:
    """chat(messages) -> str, credential from the Secure Vault.

    HTTP 429 is retried with bounded exponential backoff (default 3
    retries: waits 2s, 4s, 8s, capped at 30s; a Retry-After header,
    when present, wins within the same cap) instead of failing at
    once.
    """

    def __init__(self, model: str = DEFAULT_MODEL, timeout: int = 180, delay: float = 4.0,
                 max_retries: int = 3, backoff_base: float = 2.0, backoff_cap: float = 30.0,
                 reasoning_effort: Optional[str] = None) -> None:
        self.model = model
        self.timeout = timeout
        self.delay = delay
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        # None = do not send the field (server default). "low" /
        # "medium" / "high" map to thinkingBudget 1024 / 8192 /
        # 24576 on Gemini 2.5 models (Google's OpenAI-compat docs);
        # "low" cuts thinking tokens and therefore latency, the same
        # role reasoning_effort="low" played for gpt-oss-120b.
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
        """POST request for one chat call (payload + headers + surrogate)."""
        payload_dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            # 4096, not 1024: thinking tokens count toward the output
            # budget, and a small cap can leave the answer body empty.
            "max_tokens": max_tokens,
        }
        if self.reasoning_effort is not None:
            payload_dict["reasoning_effort"] = self.reasoning_effort
        payload = json.dumps(payload_dict).encode("utf-8")
        request = urllib.request.Request(
            GEMINI_URL, data=payload,
            headers={"Content-Type": "application/json",
                     "User-Agent": BROWSER_UA}, method="POST")
        add_surrogate_to_request(request, "custom.gemini", allowed_hosts=[GEMINI_HOST])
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
