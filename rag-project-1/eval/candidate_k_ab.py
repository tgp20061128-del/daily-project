"""A/B for the rerank pool size: candidate_k 10 vs 15 vs 20.

Background: rerank cross_doc is stuck at 17/20 because cross-01's
expected doc sits at fusion rank 12 (outside the Top-10 pool) and
cross-02's doc scores 6th after reranking. A deeper pool may let
those docs into the reranked Top-3.

Method: for each (item, rewrite) pair, score the fused Top-20
candidates ONCE with the cross-encoder, then derive the K=10/15/20
Top-3 lists from that single scoring pass (same pairs, same scores,
so the K=10 column equals a standalone candidate_k=10 run up to
batch numerics). Each derived Top-3 goes through the same per-doc
diversification (max_per_doc=1) as the live path, then is scored
with app.evaluate._run_mode and app.ragas_eval._score_items, so the
numbers are directly comparable to eval/results_100_*.json and
eval/results_ragas*.json.

Usage:
    .venv/bin/python eval/candidate_k_ab.py [--out eval/results_candidate_k_ab.json]

Takes ~60-80 min on local CPU (200 items x 20 pairs). The output
file is written after every (rewrite, K) block, so an interrupted
run keeps what finished.
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluate import _history_for, _load_items, _run_mode
from app.ingest import build_index
from app.ragas import TOP_K
from app.ragas_eval import _score_items
from app.retrieval import (
    BM25,
    HybridRetriever,
    VectorStore,
    default_embedding_function,
    diversify_ranking,
    gate_refuses,
    get_reranker,
    rerank,
    rewrite_query,
)

BASE = Path(__file__).resolve().parent.parent
QA_PATH = BASE / "eval" / "qa_100.jsonl"
CHROMA_DIR = BASE / "data" / "chroma"
OUT_PATH = BASE / "eval" / "results_candidate_k_ab.json"
CANDIDATE_KS = (10, 15, 20)
POOL_K = 20


def main():
    parser = argparse.ArgumentParser(description="A/B candidate_k 10 vs 15 vs 20 for hybrid_rerank.")
    parser.add_argument("--out", default=str(OUT_PATH))
    parser.add_argument("--embedding", default="bge-small-zh-v1.5",
                        choices=["default", "bge-small-zh-v1.5"])
    args = parser.parse_args()
    out_path = Path(args.out)

    items = _load_items(QA_PATH)
    by_id = {it["id"]: it for it in items}
    chunks = build_index()
    chunks_per_doc = dict(Counter(c["doc_id"] for c in chunks))
    bm25 = BM25(chunks)
    vector_store = VectorStore(
        chunks, CHROMA_DIR,
        embedding_function=default_embedding_function(args.embedding))
    hybrid = HybridRetriever(bm25, vector_store, chunks)
    reranker = get_reranker()

    # lookup[(question, history-tuple, K)] -> [(doc, score), ...] top-3
    lookup = {}
    t0 = time.time()
    for rewrite in (False, True):
        for i, item in enumerate(items):
            history = _history_for(item, by_id, rewrite)
            q = rewrite_query(item["question"], history)
            fused = hybrid._fused_ranking(q)
            if not fused or gate_refuses(bm25.tokenized, q, fused[0][0], vocab=bm25.idf):
                for k in CANDIDATE_KS:
                    lookup[(item["question"], tuple(history), k)] = []
                continue
            candidates = [(hybrid.docs[idx], round(s, 4)) for idx, s in fused[:POOL_K]]
            ranked = rerank(q, candidates, reranker=reranker)
            for k in CANDIDATE_KS:
                lookup[(item["question"], tuple(history), k)] = diversify_ranking(
                    ranked[:k], TOP_K, max_per_doc=1)
            if (i + 1) % 20 == 0:
                print(f"  scored {i + 1}/{len(items)} items (rewrite={rewrite}) "
                      f"in {time.time() - t0:.0f}s", flush=True)
        print(f"scoring pass done (rewrite={rewrite}) in {time.time() - t0:.0f}s", flush=True)

    results = {
        "method": ("candidate_k A/B for hybrid_rerank: fused Top-20 scored once "
                   "per (item, rewrite), K=10/15/20 Top-3 derived from the same "
                   "scores, per-doc diversification max_per_doc=1, top_k=3."),
        "qa_file": str(QA_PATH),
        "corpus": {"docs": len(chunks_per_doc), "chunks": len(chunks),
                   "chunks_per_doc": chunks_per_doc},
        "embedding": args.embedding,
        "candidate_ks": list(CANDIDATE_KS),
        "results": {},
    }

    def search_fn_for(k):
        def search_fn(question, history=None):
            return lookup.get((question, tuple(history or []), k), [])
        return search_fn

    for rewrite in (False, True):
        for k in CANDIDATE_KS:
            key = f"K{k}" if not rewrite else f"K{k}+rewrite"
            print(f"scoring {key} ...", flush=True)
            ev = _run_mode(search_fn_for(k), items, by_id, rewrite)
            rg = _score_items(search_fn_for(k), items, by_id, chunks_per_doc, rewrite=rewrite)
            results["results"][key] = {"evaluate": ev, "ragas": rg}
            r = rg
            print(f"  {key}: {ev['correct']}/{ev['total']} "
                  f"top1={ev['top1_correct']} cross_doc={ev['per_category']['cross_doc']['correct']}/20 "
                  f"CP={r['context_precision']} CR={r['context_recall']} MRR={r['mrr']} "
                  f"H@1={r['hit_at_1']} H@3={r['hit_at_3']} "
                  f"cross_CP={r['per_category']['cross_doc']['context_precision']} "
                  f"cross_H3={r['per_category']['cross_doc']['hit_at_3']}", flush=True)
            out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_path} in {time.time() - t0:.0f}s")
    return results


if __name__ == "__main__":
    main()
