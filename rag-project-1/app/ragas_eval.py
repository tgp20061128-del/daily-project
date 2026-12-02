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
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from app.evaluate import _history_for, _load_items
from app.generate import LLMConfig, LLMError, generate_answer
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

ALL_MODES = ["bm25", "vector", "hybrid", "hybrid_rerank"]


def _slice_items(items, start=0, limit=None):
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


def _setup_retrieval(embedding, rerank, modes, candidate_k=DEFAULT_CANDIDATE_K):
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

    def vector_search(question, history=None):
        ranked = vector_store.search(question, top_k=TOP_K, history=history)
        if not ranked:
            return []
        top_idx = vector_store.index[ranked[0][0]["chunk_id"]]
        if gate_refuses(bm25.tokenized, rewrite_query(question, history), top_idx, vocab=bm25.idf):
            return []
        return ranked

    search_fns = {
        "bm25": lambda q, h: bm25.search(q, top_k=TOP_K, history=h),
        "vector": vector_search,
        "hybrid": lambda q, h: hybrid.search(q, top_k=TOP_K, history=h),
        "hybrid_rerank": lambda q, h: hybrid.search_with_rerank(
            q, top_k=TOP_K, candidate_k=candidate_k, reranker=reranker, history=h),
    }
    return chunks, chunks_per_doc, search_fns


def _score_items(search_fn, items, by_id, chunks_per_doc, rewrite=False):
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
        hits = search_fn(item["question"], history)
        hit_docs = [d["doc_id"] for d, _ in hits]
        if not item["expected_doc"]:
            refusal_total += 1
            refusal_correct += int(len(hits) == 0)
            continue
        n_scored += 1
        n_doc = chunks_per_doc[item["expected_doc"]]
        cp = context_precision(hit_docs, item["expected_doc"])
        cr = context_recall(hit_docs, item["expected_doc"], n_doc)
        mrr = reciprocal_rank(hit_docs, item["expected_doc"])
        h1 = float(hit_at_k(hit_docs, item["expected_doc"], 1))
        h3 = float(hit_at_k(hit_docs, item["expected_doc"], 3))
        ceil = max_recall_at_k(n_doc)
        for key, val in [("context_precision", cp), ("context_recall", cr),
                         ("mrr", mrr), ("hit_at_1", h1), ("hit_at_3", h3),
                         ("max_recall_at_k", ceil)]:
            sums[key] += val
            per_category[item["category"]][key] += val
        per_category_n[item["category"]] += 1
        details.append({
            "id": item["id"], "category": item["category"],
            "expected_doc": item["expected_doc"],
            "hit_docs": hit_docs,
            "context_precision": round(cp, 4),
            "context_recall": round(cr, 4),
            "mrr": round(mrr, 4),
            "hit_at_1": int(h1), "hit_at_3": int(h3),
        })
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


def run(embedding="bge-small-zh-v1.5", out_path=RESULTS_PATH, qa_path=QA_PATH,
        modes=None, rerank=False, rewrite_both=True, limit=None,
        candidate_k=DEFAULT_CANDIDATE_K, start=0):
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
    n_docs = len(chunks_per_doc)

    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        results = {
            "method": ("RAGAS-style retrieval metrics at top_k=3, ground truth only, "
                       "no LLM. Relevance: chunk is relevant iff its doc_id equals "
                       "the item's expected_doc (doc-level labels; no chunk-level "
                       "labels exist in the eval set)."),
            "qa_file": str(qa_path),
            "corpus": {"docs": n_docs, "chunks": len(chunks),
                       "chunks_per_doc": chunks_per_doc},
            "top_k": TOP_K,
            "embedding": embedding,
            "sample": {"total": len(_load_items(qa_path)),
                       "scored_per_run": sum(1 for it in _load_items(qa_path) if it["expected_doc"]),
                       "refusal_excluded_per_run": sum(1 for it in _load_items(qa_path) if not it["expected_doc"])},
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
    rewrite_settings = [False, True] if rewrite_both else [False]
    for mode in modes:
        for rw in rewrite_settings:
            key = mode if not rw else f"{mode}+rewrite"
            print(f"running {key} ...", flush=True)
            results["modes"][key] = _score_items(
                search_fns[mode], items, by_id, chunks_per_doc, rewrite=rw)
            r = results["modes"][key]
            print(f"  {key}: n={r['n_scored']} CP={r['context_precision']} "
                  f"CR={r['context_recall']} (max {r['max_recall_at_k']}) "
                  f"MRR={r['mrr']} H@1={r['hit_at_1']} H@3={r['hit_at_3']} "
                  f"refusal={r['refusal_correct']}/{r['refusal_total']}", flush=True)
            # Write after every mode, not just at the end: a rerank run
            # takes ~20 min per setting on CPU, and an interrupted run
            # must not lose the modes that already finished.
            out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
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


def _first_sentence(text):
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

    def chat(self, messages):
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


def _mean_or_none(values):
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def run_answer_metrics(embedding="bge-small-zh-v1.5",
                       out_path=RESULTS_ANSWERS_PATH, qa_path=QA_PATH,
                       modes=None, limit=None, judge="fake",
                       rewrite_both=True, client_source="env",
                       start=0, rewrite_only=False, reasoning_effort=None,
                       model=None):
    if judge not in ("fake", "llm"):
        raise ValueError(f"unknown judge: {judge!r} (expected 'fake' or 'llm')")
    if client_source not in ("env", "vault", "vault-groq", "vault-gemini", "vault-cerebras", "vault-siliconflow", "vault-nvidia"):
        raise ValueError(f"unknown client: {client_source!r} (expected 'env', 'vault', 'vault-groq', 'vault-gemini', 'vault-cerebras', 'vault-siliconflow' or 'vault-nvidia')")
    # --model overrides the vault client's default model; None means
    # keep the default. Only passed through when set, so the existing
    # driver tests (whose stubs take reasoning_effort only) keep
    # working unchanged.
    vault_kwargs = {"reasoning_effort": reasoning_effort}
    if model is not None:
        vault_kwargs["model"] = model
    if judge == "llm" and client_source == "vault-nvidia":
        # Key lives only in the Secure Vault (custom.nvidia); the
        # adapter sends it via surrogate, never reads it back. No .env
        # needed. reasoning_effort is accepted by the client but
        # never sent (see app/nvidia_client.py): Llama 3.1 70B
        # Instruct is not a reasoning model.
        vault_client = VaultNvidiaClient(**vault_kwargs)
        llm_judge = LLMJudge(client=vault_client)
        answer_client = vault_client
        judge_label = f"vault (custom.nvidia, {vault_client.model})"
        if reasoning_effort is not None:
            judge_label += f", reasoning_effort={reasoning_effort} (ignored by client)"
    elif judge == "llm" and client_source == "vault-siliconflow":
        # Key lives only in the Secure Vault (custom.siliconflow); the
        # adapter sends it via surrogate, never reads it back. No .env
        # needed. reasoning_effort is translated by the client to
        # SiliconFlow's own enable_thinking switch (see
        # app/siliconflow_client.py): "low" turns thinking off.
        vault_client = VaultSiliconFlowClient(**vault_kwargs)
        llm_judge = LLMJudge(client=vault_client)
        answer_client = vault_client
        judge_label = f"vault (custom.siliconflow, {vault_client.model})"
        if reasoning_effort is not None:
            judge_label += f", reasoning_effort={reasoning_effort}"
    elif judge == "llm" and client_source == "vault-cerebras":
        # Key lives only in the Secure Vault (custom.cerebras); the adapter
        # sends it via surrogate, never reads it back. No .env needed.
        vault_client = VaultCerebrasClient(**vault_kwargs)
        llm_judge = LLMJudge(client=vault_client)
        answer_client = vault_client
        judge_label = f"vault (custom.cerebras, {vault_client.model})"
        if reasoning_effort is not None:
            judge_label += f", reasoning_effort={reasoning_effort}"
    elif judge == "llm" and client_source == "vault-gemini":
        # Key lives only in the Secure Vault (custom.gemini); the adapter
        # sends it via surrogate, never reads it back. No .env needed.
        vault_client = VaultGeminiClient(**vault_kwargs)
        llm_judge = LLMJudge(client=vault_client)
        answer_client = vault_client
        judge_label = f"vault (custom.gemini, {vault_client.model})"
        if reasoning_effort is not None:
            judge_label += f", reasoning_effort={reasoning_effort}"
    elif judge == "llm" and client_source == "vault-groq":
        # Key lives only in the Secure Vault (custom.groq); the adapter
        # sends it via surrogate, never reads it back. No .env needed.
        vault_client = VaultGroqClient(**vault_kwargs)
        llm_judge = LLMJudge(client=vault_client)
        answer_client = vault_client
        judge_label = f"vault (custom.groq, {vault_client.model})"
        if reasoning_effort is not None:
            judge_label += f", reasoning_effort={reasoning_effort}"
    elif judge == "llm" and client_source == "vault":
        # Key lives only in the Secure Vault (custom.zhipu); the adapter
        # sends it via surrogate, never reads it back. No .env needed.
        vault_client = VaultZhipuClient()
        llm_judge = LLMJudge(client=vault_client)
        answer_client = vault_client
        judge_label = f"vault (custom.zhipu, {vault_client.model})"
    elif judge == "llm":
        cfg = LLMConfig()
        if not cfg.configured:
            raise LLMError(
                "LLM 未配置：真实评判需要 .env 配好 LLM_API_KEY / LLM_BASE_URL / "
                "LLM_MODEL；先跑 --judge fake 做冒烟，或配好 key 再跑 --judge llm。")
        llm_judge = LLMJudge()
        answer_client = None
        judge_label = f"llm ({cfg.model})"
    else:
        llm_judge = FakeJudge()
        answer_client = PassageEchoClient()
        judge_label = "fake (deterministic stand-in, no key, no network)"
    modes = list(modes) if modes else ["bm25"]
    all_items = _load_items(qa_path)
    items = _slice_items(all_items, start, limit)
    # History lookup uses the full list (see _slice_items): a sliced
    # multi_turn item keeps its follow_up_to chain.
    by_id = {it["id"]: it for it in all_items}
    chunks, chunks_per_doc, search_fns = _setup_retrieval(embedding, False, modes)
    embed_fn = default_embedding_function(embedding)

    # Merge only with a previous run made by the same judge: fake and
    # real numbers must never share one file.
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        if results.get("judge") != judge:
            results = None
    else:
        results = None
    if results is None:
        total = _load_items(qa_path)
        results = {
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

    rewrite_settings = ([True] if rewrite_only else
                        [False, True] if rewrite_both else [False])
    stop_all = False
    for mode in modes:
        for rw in rewrite_settings:
            key = mode if not rw else f"{mode}+rewrite"
            print(f"running answer metrics {key} (judge={judge}) ...", flush=True)
            fh_values, ar_values = [], []
            per_category = defaultdict(lambda: defaultdict(list))
            n_scored = 0
            missed = 0
            errors = 0
            refusal_correct = 0
            refusal_total = 0
            consec_429 = 0
            stopped_early = False
            stop_reason = None
            details = []
            for item in items:
                history = _history_for(item, by_id, rw)
                hits = search_fns[mode](item["question"], history)
                if not item["expected_doc"]:
                    refusal_total += 1
                    refusal_correct += int(len(hits) == 0)
                    continue
                if not hits:
                    missed += 1
                    continue
                passages = [{"doc_id": d["doc_id"], "chunk_id": d["chunk_id"],
                             "text": d["text"]} for d, _ in hits]
                try:
                    if answer_client is not None:
                        answer = generate_answer(
                            item["question"], passages, client=answer_client)
                    else:
                        answer = generate_answer(item["question"], passages)
                    scored = score_answer(
                        item["question"], answer, passages, llm_judge, embed_fn)
                except LLMError as e:
                    errors += 1
                    details.append({
                        "id": item["id"], "category": item["category"],
                        "error": str(e),
                    })
                    # Circuit breaker: 5 consecutive HTTP 429s means the
                    # free tier is throttling the run. Stop instead of
                    # hammering the API; partial results stay on disk.
                    if "429" in str(e):
                        consec_429 += 1
                    else:
                        consec_429 = 0
                    if consec_429 >= 5:
                        stopped_early = True
                        stop_reason = ("stopped after 5 consecutive HTTP 429 "
                                       "(free-tier rate limit); rerun later")
                        stop_all = True
                        break
                    continue
                n_scored += 1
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
            results["modes"][key] = {
                "judge": judge,
                "rewrite": rw,
                "n_scored": n_scored,
                "missed": missed,
                "errors": errors,
                "refusal_correct": refusal_correct,
                "refusal_total": refusal_total,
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
            r = results["modes"][key]
            print(f"  {key}: n={r['n_scored']} faithfulness={r['faithfulness']} "
                  f"answer_relevancy={r['answer_relevancy']} missed={missed} "
                  f"errors={errors} refusal={refusal_correct}/{refusal_total}"
                  + (f" STOPPED EARLY: {stop_reason}" if stopped_early else ""),
                  flush=True)
            out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            if stop_all:
                break
        if stop_all:
            break
    print(f"wrote {out_path}")
    return results


def build_parser():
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
    parser.add_argument("--client", default="env", choices=["env", "vault", "vault-groq", "vault-gemini", "vault-cerebras", "vault-siliconflow", "vault-nvidia"],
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
                             "(meta/llama-3.1-70b-instruct) instead")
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
