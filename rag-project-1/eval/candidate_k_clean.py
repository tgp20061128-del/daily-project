"""Clean K10 vs K15 comparison for hybrid_rerank, live path only.

Unlike eval/candidate_k_ab.py (which scored a fused Top-20 pool once and
derived K=10/15/20 from the same scores), this script runs the exact live
path for ONE candidate_k per process: HybridRetriever.search_with_rerank
with candidate_k=K, diversify=True, max_per_doc=1, bge embedding, no
rewrite. One config per fresh process; rerank scores at most K pairs per
item (small batches), so memory stays bounded.

Usage:
    .venv/bin/python eval/candidate_k_clean.py --candidate-k 10 --out eval/results_candidate_k_clean_10.json
    .venv/bin/python eval/candidate_k_clean.py --candidate-k 15 --out eval/results_candidate_k_clean_15.json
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
from app.ragas_eval import _score_items
from app.retrieval import (
    BM25,
    HybridRetriever,
    VectorStore,
    default_embedding_function,
    get_reranker,
)

BASE = Path(__file__).resolve().parent.parent
QA_PATH = BASE / "eval" / "qa_100.jsonl"
CHROMA_DIR = BASE / "data" / "chroma"


def main():
    parser = argparse.ArgumentParser(description="Clean live-path candidate_k comparison.")
    parser.add_argument("--candidate-k", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--embedding", default="bge-small-zh-v1.5",
                        choices=["default", "bge-small-zh-v1.5"])
    args = parser.parse_args()
    t0 = time.time()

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

    def search_fn(question, history=None):
        return hybrid.search_with_rerank(
            question, top_k=3, candidate_k=args.candidate_k, reranker=reranker,
            history=history, diversify=True, max_per_doc=1)

    ev = _run_mode(search_fn, items, by_id, rewrite=False)
    rg = _score_items(search_fn, items, by_id, chunks_per_doc, rewrite=False)
    results = {
        "method": (f"clean live-path hybrid_rerank, candidate_k={args.candidate_k}, "
                   "bge-small-zh-v1.5, per-doc diversification max_per_doc=1, top_k=3, "
                   "no rewrite, one config per fresh process"),
        "qa_file": str(QA_PATH),
        "candidate_k": args.candidate_k,
        "embedding": args.embedding,
        "evaluate": ev,
        "ragas": rg,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"K{args.candidate_k}: {ev['correct']}/{ev['total']} "
          f"top1={ev['top1_correct']} cross_doc={ev['per_category']['cross_doc']['correct']}/20 "
          f"CP={rg['context_precision']} CR={rg['context_recall']} MRR={rg['mrr']} "
          f"H@1={rg['hit_at_1']} H@3={rg['hit_at_3']} "
          f"cross_CP={rg['per_category']['cross_doc']['context_precision']} "
          f"cross_H3={rg['per_category']['cross_doc']['hit_at_3']} "
          f"in {time.time() - t0:.0f}s -> {args.out}", flush=True)
    return results


if __name__ == "__main__":
    main()
