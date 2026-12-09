"""RAGAS-style retrieval evaluation (ground truth only, no LLM).

Runs every retrieval mode on eval/qa_100.jsonl and scores each question
with the pure functions in app/ragas.py:

- Context Precision (RAGAS rank-weighted formula)
- Context Recall (retrieved relevant chunks / chunks in the expected doc)
- MRR, Hit@1, Hit@3 (doc-level: a chunk counts when its doc is the
  expected doc)

Refusal items (the 20 no_answer questions, expected_doc == "") are
excluded from every retrieval-metric denominator -- refusing is a gate
decision, not a retrieval result -- and are counted separately as
refusal_correct / refusal_total per mode.

Usage:
    # smoke test, 5 items, BM25 only
    .venv/bin/python -m app.ragas_eval --limit 5 --modes bm25
    # full run, all non-rerank modes x rewrite on/off (bge embeddings)
    .venv/bin/python -m app.ragas_eval --out eval/results_ragas.json
    # rerank modes only (slow: ~20 min CPU for 100 items); merges into
    # the same output file, keeping the earlier modes
    .venv/bin/python -m app.ragas_eval --rerank --modes hybrid_rerank \\
        --out eval/results_ragas.json

Embedding default is bge-small-zh-v1.5, matching the earlier 100-item
result files (results_100*.json). Rerank mode also needs the
bge-reranker-base cross-encoder (~1.1 GB, cached).

Answer-side metrics (--answer-metrics, see run_answer_metrics):
faithfulness + answer relevancy, scored per item from a generated
answer with a judge (app/ragas_judge.py). --judge fake (default)
uses PassageEchoClient answers + FakeJudge: no key, no network,
numbers only prove the wiring. --judge llm uses generate_answer()
and LLMJudge over the configured LLM (.env); it fails fast when the
LLM is not configured and costs 3 LLM calls per scored item.
Output goes to eval/results_ragas_answers.json by default.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from app.contexts import TimedBlock, atomic_write_json_text
from app.evaluate import _history_for, _load_items
from app.generate import (
    ChatClient,
    LLMConfig,
    LLMError,
    LLMHTTPError,
    LLMNotConfiguredError,
    generate_answer,
)
from app.ingest import build_index
from app.ragas import (
    TOP_K,
    context_precision,
    context_recall,
    hit_at_k,
    max_recall_at_k,
    reciprocal_rank,
)
from app.ragas_judge import (
    N_GENERATED_QUESTIONS,
    FakeJudge,
    LLMJudge,
    score_answer,
)
from app.zhipu_client import VaultZhipuClient
from app.groq_client import VaultGroqClient
from app.gemini_client import VaultGeminiClient
from app.cerebras_client import VaultCerebrasClient
from app.siliconflow_client import VaultSiliconFlowClient
from app.nvidia_client import VaultNvidiaClient
from app.relay_client import VaultRelayClient
from app.retrieval import (
    BM25,
    DEFAULT_CANDIDATE_K,
    HybridRetriever,
    VectorStore,
    default_embedding_function,
    gate_refuses,
    get_reranker,
    rewrite_query,
)

BASE = Path(__file__).resolve().parent.parent
QA_PATH = BASE / "eval" / "qa_100.jsonl"
RESULTS_PATH = BASE / "eval" / "results_ragas.json"
RESULTS_ANSWERS_PATH = BASE / "eval" / "results_ragas_answers.json"
CHROMA_DIR = BASE / "data" / "chroma"

logger = logging.getLogger(__name__)

ALL_MODES = ["bm25", "vector", "hybrid", "hybrid_rerank"]


def _slice_items(items: list[dict[str, Any]], start: int = 0, limit: int | None = None) -> list[dict[str, Any]]:
    """Slice ``items[start:start+limit]`` for chunked runs.

    ``limit=None`` means "to the end". Negative ``start``/``limit`` is
    a caller error, not an empty slice. The slice only decides which
    items get *scored*; the full item list is still used for the
    ``by_id`` history lookup (see run()/run_answer_metrics), so a
    multi_turn item at a chunk boundary keeps its follow_up_to chain
    and the chunked numbers stay comparable to a full run.
    """
    if start is None:
        start = 0
    if start < 0:
        raise ValueError(f"--start must be >= 0, got {start}")
    if limit is not None and limit < 0:
        raise ValueError(f"--limit must be >= 0, got {limit}")
    if limit is None:
        return items[start:]
    return items[start:start + limit]


def _vector_search_fn(vector_store: VectorStore | None, bm25: BM25) -> Callable[[str, list[str]], list[tuple[dict[str, Any], float]]]:
    """Gated vector search: same gate as /ask (empty list = refused)."""
    def vector_search(question: str, history: list[str] | None = None) -> list[tuple[dict[str, Any], float]]:
        ranked = vector_store.search(question, top_k=TOP_K, history=history)
        if not ranked:
            return []
        top_idx = vector_store.index[ranked[0][0]["chunk_id"]]
        if gate_refuses(bm25.tokenized, rewrite_query(question, history), top_idx, vocab=bm25.idf):
            return []
        return ranked
    return vector_search


def _setup_retrieval(embedding: str, rerank: bool, modes: list[str], candidate_k: int = DEFAULT_CANDIDATE_K) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Callable[[str, list[str]], list[tuple[dict[str, Any], float]]]]]:
    """Build retrievers + gated search fns shared by both drivers.

    Returns ``(chunks, chunks_per_doc, search_fns)``. The vector store
    (and reranker) are only built when a requested mode needs them, so
    a BM25-only run never loads the embedding model or the 1.1 GB
    cross-encoder. Behaviour of the retrieval driver is unchanged:
    same retrievers, same gate, same search fns as before.
    """
    chunks = build_index()
    chunks_per_doc = dict(Counter(c["doc_id"] for c in chunks))
    bm25 = BM25(chunks)
    need_vector = any(m in ("vector", "hybrid", "hybrid_rerank") for m in modes)
    vector_store = None
    hybrid = None
    if need_vector:
        vector_store = VectorStore(
            chunks, CHROMA_DIR,
            embedding_function=default_embedding_function(embedding))
        hybrid = HybridRetriever(bm25, vector_store, chunks)
    reranker = get_reranker() if rerank else None
    search_fns = {
        "bm25": lambda q, h: bm25.search(q, top_k=TOP_K, history=h),
        "vector": _vector_search_fn(vector_store, bm25),
        "hybrid": lambda q, h: hybrid.search(q, top_k=TOP_K, history=h),
        "hybrid_rerank": lambda q, h: hybrid.search_with_rerank(
            q, top_k=TOP_K, candidate_k=candidate_k, reranker=reranker, history=h),
    }
    return chunks, chunks_per_doc, search_fns


def _score_one(item: dict[str, Any], search_fn: Callable[[str, list[str]], list[tuple[dict[str, Any], float]]], history: list[str], chunks_per_doc: dict[str, int]) -> tuple[list[str], dict[str, float]]:
    """RAGAS metrics for one scored (non-refusal) item.

    Returns ``(hit_docs, values)`` where values holds the six
    per-item metric values.
    """
    hits = search_fn(item["question"], history)
    hit_docs = [d["doc_id"] for d, _ in hits]
    n_doc = chunks_per_doc[item["expected_doc"]]
    return hit_docs, {
        "context_precision": context_precision(hit_docs, item["expected_doc"]),
        "context_recall": context_recall(hit_docs, item["expected_doc"], n_doc),
        "mrr": reciprocal_rank(hit_docs, item["expected_doc"]),
        "hit_at_1": float(hit_at_k(hit_docs, item["expected_doc"], 1)),
        "hit_at_3": float(hit_at_k(hit_docs, item["expected_doc"], 3)),
        "max_recall_at_k": max_recall_at_k(n_doc),
    }


def _finish_scores(sums: dict[str, float], per_category: dict[str, dict[str, float]], per_category_n: Counter[str], n_scored: int,
                   refusal_correct: int, refusal_total: int, details: list[dict[str, Any]], rewrite: bool) -> dict[str, Any]:
    """Mean metrics + per-category means + the _score_items result dict."""
    metrics = {k: round(v / n_scored, 4) if n_scored else None for k, v in sums.items()}
    per_cat = {
        cat: {"n": per_category_n[cat],
              **{k: round(v / per_category_n[cat], 4) for k, v in vals.items()}}
        for cat, vals in sorted(per_category.items())
    }
    return {
        "rewrite": rewrite,
        "n_scored": n_scored,
        "refusal_correct": refusal_correct,
        "refusal_total": refusal_total,
        **metrics,
        "per_category": per_cat,
        "details": details,
    }


def _score_items(search_fn: Callable[[str, list[str]], list[tuple[dict[str, Any], float]]], items: list[dict[str, Any]], by_id: dict[str, dict[str, Any]], chunks_per_doc: dict[str, int], rewrite: bool = False) -> dict[str, Any]:
    """Score one mode: RAGAS metrics over non-refusal items + refusal count.

    search_fn(question, history) -> [(doc, score), ...] (top_k), already
    gated exactly like /ask (empty list = refused).
    """
    sums = defaultdict(float)
    per_category = defaultdict(lambda: defaultdict(float))
    per_category_n = Counter()
    n_scored = 0
    refusal_correct = 0
    refusal_total = 0
    details = []
    for item in items:
        history = _history_for(item, by_id, rewrite)
        if not item["expected_doc"]:
            refusal_total += 1
            refusal_correct += int(len(search_fn(item["question"], history)) == 0)
            continue
        n_scored += 1
        hit_docs, vals = _score_one(item, search_fn, history, chunks_per_doc)
        for key, val in vals.items():
            sums[key] += val
            per_category[item["category"]][key] += val
        per_category_n[item["category"]] += 1
        details.append({
            "id": item["id"], "category": item["category"],
            "expected_doc": item["expected_doc"],
            "hit_docs": hit_docs,
            "context_precision": round(vals["context_precision"], 4),
            "context_recall": round(vals["context_recall"], 4),
            "mrr": round(vals["mrr"], 4),
            "hit_at_1": int(vals["hit_at_1"]), "hit_at_3": int(vals["hit_at_3"]),
        })
    return _finish_scores(sums, per_category, per_category_n, n_scored,
                          refusal_correct, refusal_total, details, rewrite)


def _results_skeleton(qa_path: str | Path, embedding: str, chunks: list[dict[str, Any]], chunks_per_doc: dict[str, int]) -> dict[str, Any]:
    """Fresh results dict for a retrieval run (no previous file)."""
    total = _load_items(qa_path)
    return {
        "method": ("RAGAS-style retrieval metrics at top_k=3, ground truth only, "
                   "no LLM. Relevance: chunk is relevant iff its doc_id equals "
                   "the item's expected_doc (doc-level labels; no chunk-level "
                   "labels exist in the eval set)."),
        "qa_file": str(qa_path),
        "corpus": {"docs": len(chunks_per_doc), "chunks": len(chunks),
                   "chunks_per_doc": chunks_per_doc},
        "top_k": TOP_K,
        "embedding": embedding,
        "sample": {"total": len(total),
                   "scored_per_run": sum(1 for it in total if it["expected_doc"]),
                   "refusal_excluded_per_run": sum(1 for it in total if not it["expected_doc"])},
        "definitions": {
            "context_precision": "RAGAS: sum_k P@k * v_k / sum_k v_k over the top-3 ranked chunks; v_k=1 iff chunk k is relevant. Rewards relevant chunks ranked early.",
            "context_recall": "Relevant chunks retrieved in top-3 / total chunks in the expected doc. Ceiling at top-3 is min(3, N)/N (see max_recall_at_k).",
            "max_recall_at_k": "Mean over scored items of min(3, N)/N -- the best recall achievable at top-3 given doc sizes.",
            "mrr": "Mean reciprocal rank of the first relevant chunk (doc-level), 0 if none in top-3.",
            "hit_at_1": "Share of scored items whose top-1 chunk is from the expected doc.",
            "hit_at_3": "Share of scored items whose expected doc appears anywhere in top-3.",
            "refusal_handling": "The 20 no_answer items are excluded from every retrieval-metric denominator (n_scored=80 per full run); refusal is a gate decision, counted separately as refusal_correct/refusal_total per mode.",
        },
        "modes": {},
    }


def _run_mode_setting(results: dict[str, Any], key: str, search_fn: Callable[[str, list[str]], list[tuple[dict[str, Any], float]]], items: list[dict[str, Any]], by_id: dict[str, dict[str, Any]], chunks_per_doc: dict[str, int], rw: bool, out_path: Path) -> None:
    """Score one mode+rewrite setting, log it, and persist the file."""
    logger.info("[%s] running ...", key)
    with TimedBlock(f"[{key}] scoring", logger):
        results["modes"][key] = _score_items(
            search_fn, items, by_id, chunks_per_doc, rewrite=rw)
    r = results["modes"][key]
    logger.info("[%s] n=%s CP=%s CR=%s (max %s) MRR=%s H@1=%s H@3=%s refusal=%s/%s",
                key, r["n_scored"], r["context_precision"], r["context_recall"],
                r["max_recall_at_k"], r["mrr"], r["hit_at_1"], r["hit_at_3"],
                r["refusal_correct"], r["refusal_total"])
    # Write after every mode, not just at the end: a rerank run
    # takes ~20 min per setting on CPU, and an interrupted run
    # must not lose the modes that already finished.
    atomic_write_json_text(out_path, json.dumps(results, ensure_ascii=False, indent=2))


def run(embedding: str = "bge-small-zh-v1.5", out_path: Path = RESULTS_PATH, qa_path: Path = QA_PATH,
        modes: list[str] | None = None, rerank: bool = False, rewrite_both: bool = True, limit: int | None = None,
        candidate_k: int = DEFAULT_CANDIDATE_K, start: int = 0) -> dict[str, Any]:
    modes = list(modes) if modes else ["bm25", "vector", "hybrid"]
    if rerank and "hybrid_rerank" not in modes:
        modes.append("hybrid_rerank")
    all_items = _load_items(qa_path)
    items = _slice_items(all_items, start, limit)
    # History lookup uses the full list: a sliced multi_turn item keeps
    # its follow_up_to chain even when the predecessor is in another
    # chunk (only the scored set is sliced).
    by_id = {it["id"]: it for it in all_items}
    chunks, chunks_per_doc, search_fns = _setup_retrieval(embedding, rerank, modes, candidate_k)

    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        results = _results_skeleton(qa_path, embedding, chunks, chunks_per_doc)
    rewrite_settings = [False, True] if rewrite_both else [False]
    for mode in modes:
        for rw in rewrite_settings:
            key = mode if not rw else f"{mode}+rewrite"
            _run_mode_setting(results, key, search_fns[mode], items, by_id,
                              chunks_per_doc, rw, out_path)
    logger.info("wrote %s", out_path)
    return results


# ---------------------------------------------------------------------------
# Answer-side RAGAS metrics: faithfulness + answer relevancy.
#
# Pipeline per scored item: retrieve top-3 (same gated search fns as
# the retrieval driver) -> generate an answer -> score it with a judge
# (app/ragas_judge.py). Refusal items have no answer and are excluded
# from both denominators, counted separately; non-refusal items whose
# retrieval returns nothing are counted as `missed` (also unscored).
#
# Two judge configurations:
# - judge="fake" (default): answers come from PassageEchoClient (first
#   sentence of each retrieved passage, with its citation) and scores
#   from FakeJudge. No key, no network. Numbers from this run only
#   prove the wiring works -- they are NOT real faithfulness/relevancy.
# - judge="llm": answers from generate_answer() and verdicts/questions
#   from LLMJudge, both over the configured LLM (.env). Fails fast
#   with a clear error when the LLM is not configured; a per-item
#   LLMError is recorded as an error and the item is excluded, not
#   scored 0. Cost with the real judge: 3 LLM calls per scored item
#   (1 generation + 1 faithfulness + 1 relevancy).
# - client_source="vault": with judge="llm", the key comes from the
#   Secure Vault connection custom.zhipu (GLM-4.7-Flash) via
#   app/zhipu_client.py instead of .env; the key is never read back.
#   A 1s delay is waited before every call; a 429 is retried up to
#   3 times with bounded exponential backoff inside the client, and
#   5 consecutive HTTP 429s still stop the run (partial results are
#   kept). An empty answer raises LLMError and is recorded as an
#   error, not scored with null metrics.
# - client_source="vault-relay": same as "vault" but over the Secure
#   Vault connection custom.relay (the user's own Cloudflare Worker
#   openrouter-relay, Workers AI @cf/qwen/qwen2.5-coder-32b-instruct,
#   alias "qwen-coder-32b") via app/relay_client.py; a 2s delay is
#   waited before every call. reasoning_effort is accepted but never
#   sent: the model is not a reasoning model. Added 2026-12-04
#   because Groq drops connections after a burst of ~12 calls and
#   Zhipu drops them too; the relay is the free route that stays up.
#   The original default "llama" (@cf/meta/llama-3.1-8b-instruct)
#   was deprecated by Workers AI (502 on 2026-12-04); qwen-coder-32b
#   was verified working the same day.
# - client_source="vault-cerebras": same as "vault-gemini" but over the
#   Secure Vault connection custom.cerebras (gpt-oss-120b, the same
#   model as the Groq full run, so scores are directly comparable)
#   via app/cerebras_client.py; a 2s delay is waited before every
#   call (Cerebras free tier: 30 requests/minute, 1M tokens/day).
#   reasoning_effort is passed through the same way as vault-groq
#   (Cerebras documents low/medium/high for gpt-oss-120b, default
#   medium). Free-tier context is reported as 8,192 tokens in some
#   Nov 2026 roundups and 65k in the Cerebras skill doc; the
#   prompt-length precheck in the 2026-12-01 wiring report measures
#   the real eval prompts against the 8K figure.
# - client_source="vault-nvidia": same as "vault-siliconflow" but
#   over the Secure Vault connection custom.nvidia
#   (meta/llama-3.1-70b-instruct, a 70B judge) via
#   app/nvidia_client.py; a 2s delay is waited before every call
#   (free tier: ~40 requests/minute, ~1,000 requests/day).
#   reasoning_effort is accepted but never sent: Llama 3.1 70B
#   Instruct is not a reasoning model, and NIM documents
#   reasoning_effort only for reasoning models. --model overrides
#   the default model, e.g. nvidia/llama-3.1-nemotron-70b-instruct.
# - client_source="vault-siliconflow": same as "vault-cerebras" but
#   over the Secure Vault connection custom.siliconflow
#   (Qwen/Qwen3-8B, a permanently free model) via
#   app/siliconflow_client.py; a 2s delay is waited before every
#   call (reported free tier: 30 requests/minute). reasoning_effort
#   is translated, not sent verbatim: SiliconFlow ignores the
#   standard reasoning_effort field, so "low" sends
#   enable_thinking=false (thinking off) and "medium"/"high" send
#   enable_thinking=true. --model overrides the default model, e.g.
#   deepseek-ai/DeepSeek-V3 on the $200 trial credits.
# - client_source="vault-gemini": same as "vault" but over the Secure
#   Vault connection custom.gemini (gemini-2.5-flash) via
#   app/gemini_client.py; a 4s delay is waited before every call
#   (Gemini free tier: 15 requests/minute, 3 calls per scored item).
#   reasoning_effort is passed through the same way as vault-groq.
# ---------------------------------------------------------------------------

_PASSAGE_RE = re.compile(r"\[(?P<doc>[^\]:\[]+):(?P<chunk>[^\]\[]+)\]\n")
_SENTENCE_END_RE = re.compile(r"(?<=[。！？；])\s*")


def _first_sentence(text: str) -> str:
    """First sentence of ``text``, keeping its terminator.

    The terminator matters: the judge re-splits the echo answer into
    claims, and a sentence without its 。 would merge with the next
    one. Heading lines are skipped by the caller.
    """
    for piece in _SENTENCE_END_RE.split(text):
        piece = piece.strip()
        if piece:
            return piece
    return ""


class PassageEchoClient:
    """Fake answer client for smoke runs: builds an answer from the
    passages in the messages it is given.

    Takes the first sentence of each retrieved passage and keeps its
    ``[doc:chunk]`` marker, so the answer is by construction grounded
    in the context -- a fake-judge smoke run should therefore score
    faithfulness near 1.0, which is the expected wiring check, not a
    real result. No network, no key, deterministic.
    """

    def chat(self, messages: list[dict[str, Any]]) -> str:
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        parts = []
        matches = list(_PASSAGE_RE.finditer(user))
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(user)
            text = user[m.end():end].strip()
            # Drop the trailing "请根据以上资料回答问题。" instruction.
            text = text.split("\n\n请根据以上资料回答问题。")[0]
            # Skip Markdown headings: the first line of a chunk is often
            # a "# 标题" line, which is not a sentence to echo.
            body = "\n".join(
                ln for ln in text.splitlines()
                if ln.strip() and not ln.strip().startswith("#"))
            first = _first_sentence(body)
            if first:
                parts.append(f"{first} [{m.group('doc')}:{m.group('chunk')}]")
        return " ".join(parts) if parts else "资料中没有相关内容。"


def _mean_or_none(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


# client_source -> (vault client class NAME, Secure Vault connection name)
# The class is resolved from this module's globals at call time (not
# captured here): tests patch ragas_eval.VaultXClient with stubs, and
# a dict built at import time would keep pointing at the real class.
_VAULT_CLIENTS = {
    "vault": ("VaultZhipuClient", "custom.zhipu"),
    "vault-groq": ("VaultGroqClient", "custom.groq"),
    "vault-gemini": ("VaultGeminiClient", "custom.gemini"),
    "vault-cerebras": ("VaultCerebrasClient", "custom.cerebras"),
    "vault-siliconflow": ("VaultSiliconFlowClient", "custom.siliconflow"),
    "vault-nvidia": ("VaultNvidiaClient", "custom.nvidia"),
    "vault-relay": ("VaultRelayClient", "custom.relay"),
}


def _make_vault_client(client_source: str, vault_kwargs: dict[str, Any], reasoning_effort: str | None) -> tuple[Any, str]:
    """Vault client + judge label for a vault-* client_source.

    The key lives only in the Secure Vault; the adapter sends it via
    surrogate and never reads it back, so no .env is needed. Zhipu's
    client takes no constructor kwargs; the others take
    reasoning_effort (and an optional --model override).
    """
    cls_name, connection = _VAULT_CLIENTS[client_source]
    cls = globals()[cls_name]
    client = cls() if client_source == "vault" else cls(**vault_kwargs)
    label = f"vault ({connection}, {client.model})"
    if reasoning_effort is not None:
        label += f", reasoning_effort={reasoning_effort}"
        if client_source in ("vault-nvidia", "vault-relay"):
            label += " (ignored by client)"
    return client, label


def _select_answer_clients(judge: str, client_source: str, reasoning_effort: str | None, model: str | None) -> tuple[FakeJudge | LLMJudge, ChatClient | None, str]:
    """(llm_judge, answer_client, judge_label) for the requested judge.

    judge="fake" needs no key; judge="llm" with a vault-* source uses
    the Secure Vault client, otherwise the .env LLM (fails fast when
    unconfigured).
    """
    vault_kwargs = {"reasoning_effort": reasoning_effort}
    if model is not None:
        vault_kwargs["model"] = model
    if judge == "llm" and client_source in _VAULT_CLIENTS:
        client, label = _make_vault_client(client_source, vault_kwargs, reasoning_effort)
        return LLMJudge(client=client), client, label
    if judge == "llm":
        cfg = LLMConfig()
        if not cfg.configured:
            raise LLMNotConfiguredError(
                "LLM 未配置：真实评判需要 .env 配好 LLM_API_KEY / LLM_BASE_URL / "
                "LLM_MODEL；先跑 --judge fake 做冒烟，或配好 key 再跑 --judge llm。")
        return LLMJudge(), None, f"llm ({cfg.model})"
    return FakeJudge(), PassageEchoClient(), "fake (deterministic stand-in, no key, no network)"


def _load_answer_results(out_path: Path, judge: str) -> dict[str, Any] | None:
    """Previous answer-metrics results, or None.

    Merge only with a previous run made by the same judge: fake and
    real numbers must never share one file.
    """
    if not out_path.exists():
        return None
    results = json.loads(out_path.read_text(encoding="utf-8"))
    return results if results.get("judge") == judge else None


def _init_answer_results(qa_path: str | Path, embedding: str, judge: str, judge_label: str, chunks: list[dict[str, Any]], chunks_per_doc: dict[str, int]) -> dict[str, Any]:
    """Fresh results dict for an answer-metrics run (or a new judge)."""
    total = _load_items(qa_path)
    return {
        "method": ("RAGAS answer-side metrics at top_k=3: faithfulness "
                   "(supported claims / total claims) and answer "
                   "relevancy (mean cosine similarity between the "
                   "original question and the questions the judge "
                   "generates from the answer). Answers are generated "
                   "per item from the retrieved passages."),
        "qa_file": str(qa_path),
        "corpus": {"docs": len(chunks_per_doc), "chunks": len(chunks),
                   "chunks_per_doc": chunks_per_doc},
        "top_k": TOP_K,
        "embedding": embedding,
        "judge": judge,
        "judge_label": judge_label,
        "sample": {"total": len(total),
                   "scored_per_run": sum(1 for it in total if it["expected_doc"]),
                   "refusal_excluded_per_run": sum(1 for it in total if not it["expected_doc"])},
        "definitions": {
            "faithfulness": "RAGAS: supported claims / total claims in the generated answer, judged against the retrieved passages. None when the answer has no claims.",
            "answer_relevancy": "RAGAS: mean cosine similarity between the original question and the questions the judge generates from the answer (bge-small-zh-v1.5 embeddings unless --embedding says otherwise). None when the judge generates no questions.",
            "missed": "Non-refusal items whose retrieval returned nothing, so no answer exists to score.",
            "errors": "Items excluded because an LLM call failed (generation or judging); recorded in details, never scored 0.",
            "refusal_handling": "The 20 no_answer items are excluded from both denominators (refusing is a gate decision); refusal_correct/refusal_total are counted separately per mode.",
            "fake_judge_warning": "With --judge fake, answers echo the passages and verdicts are lexical overlap, so faithfulness is expected near 1.0. That only proves the wiring; real numbers need --judge llm with a configured key.",
        },
        "modes": {},
    }


def _rate_limit_breaker(error: LLMError, consec_429: int, limit: int = 5) -> tuple[int, bool, str | None]:
    """429 circuit breaker: (new count, stop?, reason).

    Five consecutive HTTP 429s mean the free tier is throttling the
    run; stop instead of hammering the API. Any other error resets
    the count. Only a typed 429 counts -- a plain LLMError whose
    message happens to mention 429 does not trip the breaker.
    """
    if isinstance(error, LLMHTTPError) and error.status_code == 429:
        consec_429 += 1
    else:
        consec_429 = 0
    if consec_429 >= limit:
        return consec_429, True, ("stopped after 5 consecutive HTTP 429 "
                                  "(free-tier rate limit); rerun later")
    return consec_429, False, None


def _score_one_answer(item: dict[str, Any], mode: str, rw: bool, search_fns: dict[str, Callable[[str, list[str]], list[tuple[dict[str, Any], float]]]], by_id: dict[str, dict[str, Any]], answer_client: ChatClient | None, llm_judge: FakeJudge | LLMJudge, embed_fn: Callable[[list[str]], list[list[float]]]) -> tuple[str, Any]:
    """One item: retrieve, generate, judge.

    Returns ("refusal", 0/1), ("missed", None) or ("scored", (answer,
    scored)). Raises LLMError when generation or judging fails; the
    caller records it as an error, never as a 0.
    """
    history = _history_for(item, by_id, rw)
    hits = search_fns[mode](item["question"], history)
    if not item["expected_doc"]:
        return "refusal", int(len(hits) == 0)
    if not hits:
        return "missed", None
    passages = [{"doc_id": d["doc_id"], "chunk_id": d["chunk_id"],
                 "text": d["text"]} for d, _ in hits]
    if answer_client is not None:
        answer = generate_answer(item["question"], passages, client=answer_client)
    else:
        answer = generate_answer(item["question"], passages)
    scored = score_answer(item["question"], answer, passages, llm_judge, embed_fn)
    return "scored", (answer, scored)


def _record_scored(item: dict[str, Any], answer: str, scored: dict[str, Any], acc: dict[str, int], fh_values: list[float | None], ar_values: list[float | None], per_category: dict[str, dict[str, list[float | None]]], details: list[dict[str, Any]]) -> None:
    """Fold one scored item into the running totals."""
    acc["n_scored"] += 1
    fh_values.append(scored["faithfulness"])
    ar_values.append(scored["answer_relevancy"])
    per_category[item["category"]]["faithfulness"].append(scored["faithfulness"])
    per_category[item["category"]]["answer_relevancy"].append(scored["answer_relevancy"])
    details.append({
        "id": item["id"], "category": item["category"],
        "answer": answer,
        "faithfulness": scored["faithfulness"],
        "answer_relevancy": scored["answer_relevancy"],
        "n_claims": scored["n_claims"],
        "n_questions": scored["n_questions"],
    })


def _mode_entry(judge: str, rw: bool, acc: dict[str, int], stopped_early: bool, stop_reason: str | None,
                fh_values: list[float | None], ar_values: list[float | None], per_category: dict[str, dict[str, list[float | None]]], details: list[dict[str, Any]]) -> dict[str, Any]:
    """The results["modes"][key] entry for one finished mode setting."""
    return {
        "judge": judge,
        "rewrite": rw,
        "n_scored": acc["n_scored"],
        "missed": acc["missed"],
        "errors": acc["errors"],
        "refusal_correct": acc["refusal_correct"],
        "refusal_total": acc["refusal_total"],
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "faithfulness": _mean_or_none(fh_values),
        "answer_relevancy": _mean_or_none(ar_values),
        "per_category": {
            cat: {"n": len(vals["faithfulness"]),
                  "faithfulness": _mean_or_none(vals["faithfulness"]),
                  "answer_relevancy": _mean_or_none(vals["answer_relevancy"])}
            for cat, vals in sorted(per_category.items())
        },
        "details": details,
    }


def _record_answer_error(item: dict[str, Any], error: LLMError, acc: dict[str, int], details: list[dict[str, Any]]) -> tuple[bool, str | None]:
    """Fold one failed item into the running totals.

    Returns (stop, reason): the 429 breaker trips after 5 consecutive
    HTTP 429s; any other error resets the count.
    """
    acc["errors"] += 1
    details.append({
        "id": item["id"], "category": item["category"],
        "error": str(error),
    })
    logger.warning("[%s] id=%s error=%s", item["category"], item["id"], error)
    acc["consec_429"], stop, reason = _rate_limit_breaker(error, acc["consec_429"])
    return stop, reason


def _run_answer_mode(key: str, mode: str, rw: bool, items: list[dict[str, Any]], by_id: dict[str, dict[str, Any]], search_fns: dict[str, Callable[[str, list[str]], list[tuple[dict[str, Any], float]]]],
                     answer_client: ChatClient | None, llm_judge: FakeJudge | LLMJudge, embed_fn: Callable[[list[str]], list[list[float]]], judge: str) -> tuple[dict[str, Any], bool]:
    """Score one mode+rewrite setting; returns (entry, stopped_early)."""
    fh_values, ar_values = [], []
    per_category = defaultdict(lambda: defaultdict(list))
    acc = {"n_scored": 0, "missed": 0, "errors": 0,
           "refusal_correct": 0, "refusal_total": 0, "consec_429": 0}
    stopped_early = False
    stop_reason = None
    details = []
    for item in items:
        try:
            outcome, payload = _score_one_answer(
                item, mode, rw, search_fns, by_id, answer_client, llm_judge, embed_fn)
        except LLMError as e:
            stop, stop_reason = _record_answer_error(item, e, acc, details)
            if stop:
                stopped_early = True
                break
            continue
        if outcome == "refusal":
            acc["refusal_total"] += 1
            acc["refusal_correct"] += payload
            continue
        if outcome == "missed":
            acc["missed"] += 1
            continue
        _record_scored(item, payload[0], payload[1], acc,
                       fh_values, ar_values, per_category, details)
    entry = _mode_entry(judge, rw, acc, stopped_early, stop_reason,
                        fh_values, ar_values, per_category, details)
    logger.info("[%s] n=%s faithfulness=%s answer_relevancy=%s missed=%s "
                "errors=%s refusal=%s/%s%s",
                key, entry["n_scored"], entry["faithfulness"],
                entry["answer_relevancy"], acc["missed"], acc["errors"],
                acc["refusal_correct"], acc["refusal_total"],
                f" STOPPED EARLY: {stop_reason}" if stopped_early else "")
    return entry, stopped_early


def _run_all_answer_modes(modes: list[str], rewrite_settings: list[bool], items: list[dict[str, Any]], by_id: dict[str, dict[str, Any]], search_fns: dict[str, Callable[[str, list[str]], list[tuple[dict[str, Any], float]]]],
                          answer_client: ChatClient | None, llm_judge: FakeJudge | LLMJudge, embed_fn: Callable[[list[str]], list[list[float]]], judge: str,
                          results: dict[str, Any], out_path: Path) -> None:
    """Score every mode+rewrite setting, persisting after each one.

    Stops early when a mode trips the 429 breaker; partial results
    stay on disk.
    """
    for mode in modes:
        for rw in rewrite_settings:
            key = mode if not rw else f"{mode}+rewrite"
            logger.info("[%s] running answer metrics (judge=%s) ...", key, judge)
            entry, stopped = _run_answer_mode(
                key, mode, rw, items, by_id, search_fns,
                answer_client, llm_judge, embed_fn, judge)
            results["modes"][key] = entry
            atomic_write_json_text(out_path, json.dumps(results, ensure_ascii=False, indent=2))
            if stopped:
                return


def run_answer_metrics(embedding: str = "bge-small-zh-v1.5",
                       out_path: Path = RESULTS_ANSWERS_PATH, qa_path: Path = QA_PATH,
                       modes: list[str] | None = None, limit: int | None = None, judge: str = "fake",
                       rewrite_both: bool = True, client_source: str = "env",
                       start: int = 0, rewrite_only: bool = False, reasoning_effort: str | None = None,
                       model: str | None = None) -> dict[str, Any]:
    if judge not in ("fake", "llm"):
        raise ValueError(f"unknown judge: {judge!r} (expected 'fake' or 'llm')")
    if client_source not in ("env", "vault", "vault-groq", "vault-gemini", "vault-cerebras", "vault-siliconflow", "vault-nvidia", "vault-relay"):
        raise ValueError(f"unknown client: {client_source!r} (expected 'env', 'vault', 'vault-groq', 'vault-gemini', 'vault-cerebras', 'vault-siliconflow', 'vault-nvidia' or 'vault-relay')")
    llm_judge, answer_client, judge_label = _select_answer_clients(
        judge, client_source, reasoning_effort, model)
    modes = list(modes) if modes else ["bm25"]
    all_items = _load_items(qa_path)
    items = _slice_items(all_items, start, limit)
    # History lookup uses the full list (see _slice_items): a sliced
    # multi_turn item keeps its follow_up_to chain.
    by_id = {it["id"]: it for it in all_items}
    chunks, chunks_per_doc, search_fns = _setup_retrieval(embedding, False, modes)
    embed_fn = default_embedding_function(embedding)
    results = _load_answer_results(out_path, judge)
    if results is None:
        results = _init_answer_results(
            qa_path, embedding, judge, judge_label, chunks, chunks_per_doc)
    rewrite_settings = ([True] if rewrite_only else
                        [False, True] if rewrite_both else [False])
    _run_all_answer_modes(modes, rewrite_settings, items, by_id, search_fns,
                          answer_client, llm_judge, embed_fn, judge,
                          results, out_path)
    logger.info("wrote %s", out_path)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RAGAS-style evaluation: retrieval metrics (no LLM) and answer metrics (faithfulness / answer relevancy, judge-gated).")
    parser.add_argument("--embedding", default="bge-small-zh-v1.5",
                        choices=["default", "bge-small-zh-v1.5"])
    parser.add_argument("--qa", default=str(QA_PATH))
    parser.add_argument("--out", default=str(RESULTS_PATH))
    parser.add_argument("--modes", default=None,
                        help="comma-separated subset of bm25,vector,hybrid,hybrid_rerank "
                             "(default: bm25,vector,hybrid for retrieval; bm25 for "
                             "--answer-metrics, since a real judge costs 3 LLM calls per item)")
    parser.add_argument("--rerank", action="store_true",
                        help="include hybrid_rerank (loads bge-reranker-base, slow on CPU)")
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K,
                        help="rerank pool size for hybrid_rerank (default 10)")
    parser.add_argument("--no-rewrite", dest="rewrite_both", action="store_false",
                        help="run without query rewrite only (skip the +rewrite runs)")
    parser.add_argument("--rewrite-only", dest="rewrite_only", action="store_true",
                        help="with --answer-metrics: run only the +rewrite variant "
                             "(chunked runs need one mode per output file)")
    parser.add_argument("--limit", type=int, default=None,
                        help="score only the first N items (smoke test)")
    parser.add_argument("--start", type=int, default=0,
                        help="skip the first N items; with --limit, score "
                             "items[start:start+limit] (chunked runs)")
    parser.add_argument("--answer-metrics", action="store_true",
                        help="score faithfulness + answer relevancy instead of retrieval metrics")
    parser.add_argument("--judge", default="fake", choices=["fake", "llm"],
                        help="fake: deterministic stand-in, no key (smoke only); "
                             "llm: real judge over the configured LLM (.env)")
    parser.add_argument("--client", default="env", choices=["env", "vault", "vault-groq", "vault-gemini", "vault-cerebras", "vault-siliconflow", "vault-nvidia", "vault-relay"],
                        help="with --judge llm: env reads the key from .env "
                             "(default); vault uses the Secure Vault "
                             "connection custom.zhipu (GLM-4.7-Flash) and "
                             "needs no .env key; vault-groq uses custom.groq "
                             "(openai/gpt-oss-120b) instead; vault-gemini "
                             "uses custom.gemini (gemini-2.5-flash) instead; "
                             "vault-cerebras uses custom.cerebras "
                             "(gpt-oss-120b) instead; vault-siliconflow uses "
                             "custom.siliconflow (Qwen/Qwen3-8B) instead; "
                             "vault-nvidia uses custom.nvidia "
                             "(meta/llama-3.1-70b-instruct) instead; "
                             "vault-relay uses custom.relay (the user's own "
                             "Cloudflare Worker openrouter-relay, Workers AI "
                             "llama-3.1-8b) instead")
    parser.add_argument("--model", default=None,
                        help="with --judge llm and a vault-* --client: "
                             "override the vault client's default model, "
                             "e.g. deepseek-ai/DeepSeek-V3 on SiliconFlow "
                             "(trial credits) or another Qwen3 size. "
                             "Default: each client's own default model.")
    parser.add_argument("--answers-out", default=str(RESULTS_ANSWERS_PATH),
                        help="output file for --answer-metrics")
    parser.add_argument("--reasoning-effort", default=None,
                        choices=["low", "medium", "high"],
                        help="with --client vault-groq, vault-gemini, "
                             "vault-cerebras, vault-siliconflow or "
                             "vault-nvidia: pass "
                             "reasoning_effort to the "
                             "model (default: unset, server default). For "
                             "gpt-oss, 'low' cuts reasoning tokens and "
                             "latency sharply (a 'ping' took 2.6s vs 159.5s "
                             "at default, 2026-12-01); use it for long runs "
                             "when the endpoint is slow. For gemini-2.5-flash "
                             "it maps to thinkingBudget 1024 / 8192 / 24576. "
                             "For gpt-oss-120b on Cerebras the default is "
                             "medium, same range low/medium/high. For "
                             "SiliconFlow it is translated, not sent: 'low' "
                             "turns thinking off (enable_thinking=false), "
                             "'medium'/'high' leave it on. For NVIDIA it is "
                             "accepted but never sent: Llama 3.1 70B "
                             "Instruct is not a reasoning model, and NIM "
                             "documents reasoning_effort only for reasoning "
                             "models.")
    return parser


if __name__ == "__main__":
    # Progress used to be printed to stdout; it is logging now, so the CLI
    # configures a handler here (library callers configure their own).
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args()
    if args.answer_metrics:
        modes = ([m.strip() for m in args.modes.split(",") if m.strip()]
                 if args.modes else ["bm25"])
        run_answer_metrics(embedding=args.embedding,
                           out_path=Path(args.answers_out), qa_path=Path(args.qa),
                           modes=modes, limit=args.limit, judge=args.judge,
                           rewrite_both=args.rewrite_both, client_source=args.client,
                           start=args.start, rewrite_only=args.rewrite_only,
                           reasoning_effort=args.reasoning_effort,
                           model=args.model)
    else:
        modes = ([m.strip() for m in args.modes.split(",") if m.strip()]
                 if args.modes else ["bm25", "vector", "hybrid"])
        run(embedding=args.embedding, out_path=Path(args.out), qa_path=Path(args.qa),
            modes=modes, rerank=args.rerank, rewrite_both=args.rewrite_both,
            limit=args.limit, candidate_k=args.candidate_k, start=args.start)

