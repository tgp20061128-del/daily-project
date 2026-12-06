"""LLM judges for the two answer-side RAGAS metrics.

Faithfulness: split the generated answer into claims, judge each claim
against the retrieved passages (supported / not supported), score =
supported / total. Answer relevancy: ask the judge to generate
questions the answer would answer, embed the original question and
each generated question with the project's embedding model, score =
mean cosine similarity. The pure formulas live in app/ragas.py;
this module only supplies the judge outputs they consume.

The judge interface is pluggable:

- :class:`FakeJudge`: deterministic, no network, no key. Claim
  verdicts are a lexical overlap check against the passages;
  questions are built from the answer's own sentences by a fixed
  template. It is a stand-in that exercises the pipeline, NOT a
  source of real scores -- its numbers only prove the wiring works.
- :class:`LLMJudge`: wraps :class:`app.generate.OpenAICompatibleClient`
  (same ``.env`` config as answer generation). Prompts ask for JSON;
  malformed judge output raises
  :class:`app.generate.LLMResponseFormatError` instead of
  producing a made-up score.

:func:`score_answer` runs both metrics for one
(question, answer, passages) triple. An empty answer scores nothing
(both metrics ``None``) and never calls the judge -- the same rule as
the refusal gate in /ask: no answer, no judgement.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

from app.generate import (
    ChatClient,
    LLMConfig,
    LLMError,
    LLMResponseFormatError,
    OpenAICompatibleClient,
)
from app.ragas import answer_relevancy, cosine_similarity, faithfulness, split_sentences

N_GENERATED_QUESTIONS = 3

# A "content token" for the fake judge's overlap check: 2+ CJK chars,
# or 3+ ASCII letters (so single characters and short particles do
# not count as evidence -- the same lesson as the refusal gate).
_CONTENT_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]{2,}|[a-zA-Z]{3,}")

FAITHFULNESS_SYSTEM = (
    "你是 RAG 评测员。判断答案里的每条陈述有没有给定资料支撑。"
    "只输出 JSON，不要输出其他文字。"
)

FAITHFULNESS_USER_TEMPLATE = (
    "资料：\n{context}\n\n答案：\n{answer}\n\n"
    "请把答案拆成独立陈述，逐条判断每条陈述是否能从资料直接得出。"
    "只输出 JSON 数组，格式：[{{\"statement\": \"陈述原文\", \"supported\": true}}]。"
    "supported 为 true 当且仅当该陈述能从资料直接得出；引用标记本身不算支撑。"
)

RELEVANCY_SYSTEM = (
    "你是 RAG 评测员。根据答案反推它能回答的问题。"
    "只输出 JSON，不要输出其他文字。"
)

RELEVANCY_USER_TEMPLATE = (
    "答案：\n{answer}\n\n"
    "请写出 {n} 个这个答案能回答的问题，只输出 JSON 字符串数组，"
    "例如 [\"问题1\", \"问题2\", \"问题3\"]，不要输出其他文字。"
)


def _parse_json_list(text: str, what: str) -> list[Any]:
    """Parse a judge reply as a JSON list; strip ```json fences first.

    Raises LLMResponseFormatError on any malformed output -- a judge
    that cannot be parsed must not silently become a score.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise LLMResponseFormatError(f"评判输出不是合法 JSON（{what}）：{str(e)[:100]}") from e
    if not isinstance(data, list):
        raise LLMResponseFormatError(f"评判输出不是 JSON 数组（{what}）。")
    return data


class Judge:
    """Judge interface: claim verdicts + questions generated from an answer."""

    def judge_claims(self, answer: str, passages: list[dict[str, Any]]) -> list[bool]:
        """One bool per claim in ``answer``; True = supported by passages.

        ``passages`` is a list of ``{"doc_id": ..., "chunk_id": ...,
        "text": ...}``. Claims with no content (e.g. only a citation)
        are skipped, not counted.
        """
        raise NotImplementedError

    def generate_questions(self, answer: str, n: int = N_GENERATED_QUESTIONS) -> list[str]:
        """Up to ``n`` questions the answer would answer."""
        raise NotImplementedError


class FakeJudge(Judge):
    """Deterministic stand-in judge: lexical overlap + template questions.

    Claim verdict: a claim is "supported" when it shares at least one
    content token with the retrieved passages. This is deliberately
    crude -- it checks that the answer's words come from the context,
    not that the judge understood anything. Real scores need LLMJudge.
    """

    def judge_claims(self, answer: str, passages: list[dict[str, Any]]) -> list[bool]:
        context = " ".join(p["text"] for p in passages)
        context_tokens = set(_CONTENT_TOKEN_RE.findall(context))
        verdicts = []
        for claim in split_sentences(answer):
            tokens = set(_CONTENT_TOKEN_RE.findall(claim))
            if not tokens:
                continue
            verdicts.append(bool(tokens & context_tokens))
        return verdicts

    def generate_questions(self, answer: str, n: int = N_GENERATED_QUESTIONS) -> list[str]:
        return [
            f"关于「{s}」的问题是什么？"
            for s in split_sentences(answer)[:n]
        ]


class LLMJudge(Judge):
    """Real judge over the configured LLM (same .env as generation).

    ``client`` may be injected (tests use a stub); otherwise an
    :class:`OpenAICompatibleClient` is built from ``LLMConfig``.
    ``temperature`` is 0 in the client, so repeated runs on the same
    input are as deterministic as the model allows.
    """

    def __init__(self, client: ChatClient | None = None, config: LLMConfig | None = None) -> None:
        self.client = client or OpenAICompatibleClient(config or LLMConfig())

    def _ask(self, system: str, user: str) -> str:
        return self.client.chat([
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ])

    @staticmethod
    def _context_text(passages: list[dict[str, Any]]) -> str:
        return "\n\n".join(
            f"[{p['doc_id']}:{p['chunk_id']}]\n{p['text']}" for p in passages
        )

    def judge_claims(self, answer: str, passages: list[dict[str, Any]]) -> list[bool]:
        reply = self._ask(
            FAITHFULNESS_SYSTEM,
            FAITHFULNESS_USER_TEMPLATE.format(
                context=self._context_text(passages), answer=answer),
        )
        items = _parse_json_list(reply, "faithfulness")
        verdicts = []
        for item in items:
            if not isinstance(item, dict) or "supported" not in item:
                raise LLMResponseFormatError("评判输出格式异常：faithfulness 每项需含 supported。")
            verdicts.append(bool(item["supported"]))
        return verdicts

    def generate_questions(self, answer: str, n: int = N_GENERATED_QUESTIONS) -> list[str]:
        reply = self._ask(
            RELEVANCY_SYSTEM,
            RELEVANCY_USER_TEMPLATE.format(answer=answer, n=n),
        )
        items = _parse_json_list(reply, "answer relevancy")
        questions = [q for q in items if isinstance(q, str) and q.strip()]
        return questions[:n]


def _embed_texts(embed_fn: Callable[[list[str]], list[list[float]]], texts: list[str]) -> list[list[float]]:
    """Embed a list of texts with the project's embedding function.

    Prefers ``embed_query`` (bge applies its query instruction there,
    which is right for questions); falls back to calling the function
    itself (Chroma's default ONNX embedding).
    """
    embed = getattr(embed_fn, "embed_query", None) or embed_fn
    return embed(texts)


def score_answer(question: str, answer: str, passages: list[dict[str, Any]], judge: Judge, embed_fn: Callable[[list[str]], list[list[float]]]) -> dict[str, Any]:
    """Score one (question, answer, passages) triple with both metrics.

    Returns ``{"faithfulness": float|None, "answer_relevancy":
    float|None, "n_claims": int, "n_questions": int, "verdicts":
    list[bool], "generated_questions": list[str]}``. An empty answer
    returns None for both metrics and never calls the judge.
    """
    result = {
        "faithfulness": None,
        "answer_relevancy": None,
        "n_claims": 0,
        "n_questions": 0,
        "verdicts": [],
        "generated_questions": [],
    }
    if not answer or not answer.strip():
        return result
    verdicts = judge.judge_claims(answer, passages)
    result["verdicts"] = verdicts
    result["n_claims"] = len(verdicts)
    result["faithfulness"] = faithfulness(verdicts)
    questions = judge.generate_questions(answer, n=N_GENERATED_QUESTIONS)
    result["generated_questions"] = questions
    result["n_questions"] = len(questions)
    if questions:
        vectors = _embed_texts(embed_fn, [question] + questions)
        q_vec = vectors[0]
        sims = [cosine_similarity(q_vec, v) for v in vectors[1:]]
        result["answer_relevancy"] = answer_relevancy(sims)
    return result
