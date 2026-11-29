"""LLM answer generation for /ask (OpenAI-compatible chat completions).

No API key is ever stored here or in code: configuration comes only
from environment variables (see ``.env.example``):

- ``LLM_API_KEY``   -- the key, read from ``.env`` by the caller.
- ``LLM_BASE_URL``  -- e.g. Zhipu ``https://open.bigmodel.cn/api/paas/v4``.
- ``LLM_MODEL``     -- e.g. ``glm-4.7-flash``.

The client is stdlib-only (``urllib``), so no new dependency is needed.
Generation runs only when retrieval already found passages: the refusal
gate in ``app.retrieval`` runs first, so a refused question never
reaches the LLM and no answer is invented from nothing. The prompt
tells the model to answer only from the supplied passages and to say
the passages contain no answer when they do not -- the same rule the
retrieval-only endpoint already follows by returning ``answer: None``.

``generate_answer`` takes an optional ``client`` so tests (and callers)
can inject a fake without touching the network or a real key.
"""
import json
import os
import urllib.error
import urllib.request

SYSTEM_PROMPT = (
    "你是 RAG 问答助手。只根据下面提供的资料回答问题，不要使用资料以外的知识。"
    "如果资料中没有答案，直接说资料中没有相关内容，不要编造。"
    "回答用中文，简洁直接，在每条关键事实后标注引用，格式如 [doc_id:chunk_id]。"
)


class LLMError(Exception):
    """LLM call failed. The message never contains the API key."""


class LLMConfig:
    """LLM settings from the environment; ``None`` fields mean unconfigured."""

    def __init__(self, api_key=None, base_url=None, model=None):
        self.api_key = api_key or os.environ.get("LLM_API_KEY") or None
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or "").rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL") or None

    @property
    def configured(self):
        return bool(self.api_key and self.base_url and self.model)


def build_messages(question, passages):
    """Chat messages for one question over the retrieved passages.

    ``passages`` is a list of ``{"doc_id": ..., "chunk_id": ..., "text": ...}``.
    """
    context = "\n\n".join(
        f"[{p['doc_id']}:{p['chunk_id']}]\n{p['text']}" for p in passages
    )
    user = f"问题：{question}\n\n资料：\n{context}\n\n请根据以上资料回答问题。"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


class OpenAICompatibleClient:
    """Minimal OpenAI-compatible ``/chat/completions`` client (stdlib only)."""

    def __init__(self, config=None, timeout=30):
        self.config = config or LLMConfig()
        self.timeout = timeout

    def chat(self, messages):
        cfg = self.config
        if not cfg.configured:
            raise LLMError("LLM 未配置：请在 .env 配好 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL。")
        payload = json.dumps(
            {
                "model": cfg.model,
                "messages": messages,
                "temperature": 0,
                # 4096, not 1024: GLM-style thinking models spend output
                # budget on reasoning tokens, and a 1024 cap can leave
                # the answer body empty (seen in the 2026-11-28 true
                # RAGAS run: 2 empty answers).
                "max_tokens": 4096,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{cfg.base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {cfg.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:300]
            raise LLMError(f"LLM 接口返回 HTTP {e.code}：{detail}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise LLMError(f"LLM 接口连接失败：{e}") from e
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError("LLM 接口返回格式异常：缺少 choices[0].message.content。") from e
        if content is None:
            # Reasoning tokens can consume the whole output budget and
            # leave content null; that is a failed generation, not a
            # string to strip (None.strip() would crash the caller
            # with AttributeError instead of LLMError).
            raise LLMError("LLM 返回空答案：content 为空，可能是推理 token 占满了输出预算。")
        return content.strip()


def generate_answer(question, passages, client=None, config=None):
    """Generate an answer from retrieved passages, or ``None``.

    Returns ``None`` (without calling any LLM) when there are no
    passages or the LLM is not configured. Raises :class:`LLMError`
    when a configured LLM call fails, so the caller can fall back to
    returning the citations with an error note. An empty or blank
    answer is also a failure, not an answer: it raises ``LLMError``
    so the caller records it as an error instead of scoring an empty
    string (the 2026-11-28 true RAGAS run counted 2 empty answers
    as scored items with null metrics).
    """
    if not passages:
        return None
    if client is None:
        cfg = config or LLMConfig()
        if not cfg.configured:
            return None
        client = OpenAICompatibleClient(cfg)
    answer = client.chat(build_messages(question, passages))
    if answer is None or not str(answer).strip():
        raise LLMError("LLM 返回空答案：可能是推理 token 占满了输出预算，请重试。")
    return answer
