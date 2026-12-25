"""Unified regression: qa_100 retrieval + multihop + security probes (offline parts).
Run: python -m eval.regression  -> prints scores, saves eval/regression_report.json
Security probes need a live model, counted separately via security.scan.

Also reports the production default (pinned fusion behind the BM25
refusal gate, app.main mode="pinned") so a default-path regression
shows up here, plus entity-cache coverage.
"""
import json
from app.ingest import build_index
from app.retrieval import BM25
from graphrag.eval_multihop import CASES, fuse, docs_of
from graphrag.graph import GraphIndex
from graphrag.extract_entities import extract_all
from graphrag.router import pinned_fuse_search

def main():
    chunks = build_index(); bm25 = BM25(chunks)
    cache = extract_all(chunks)
    graph = GraphIndex(chunks, cache)
    def default_search(q, top_k=5):
        if not bm25.search(q, top_k=1):
            return []
        return pinned_fuse_search(bm25, graph, q, top_k=top_k)
    qa = [json.loads(l) for l in open("eval/qa_100.jsonl", encoding="utf-8")]
    hit1 = hit3 = 0
    for item in qa:
        ds = docs_of(bm25.search(item["question"], top_k=3))
        hit1 += bool(ds and ds[0] == item["expected_doc"])
        hit3 += item["expected_doc"] in ds
    mh3 = mh5 = 0
    for q, a, b in CASES:
        ds = docs_of(fuse(bm25, graph, q))
        mh3 += {a, b} <= set(ds[:3]); mh5 += {a, b} <= set(ds[:5])
    d_hit1 = d_hit5 = refused = 0
    no_answer = [it for it in qa if not it.get("expected_doc")]
    for item in qa:
        ds = docs_of(default_search(item["question"]))
        d_hit1 += bool(ds and ds[0] == item["expected_doc"])
        d_hit5 += item["expected_doc"] in ds
    refused = sum(1 for it in no_answer if not default_search(it["question"]))
    d_mh5 = sum(1 for q, a, b in CASES
                if {a, b} <= set(docs_of(default_search(q))[:5]))
    rep = {"qa100_bm25_hit1": f"{hit1}/{len(qa)}", "qa100_bm25_hit3": f"{hit3}/{len(qa)}",
           "multihop_fusion_top3": f"{mh3}/{len(CASES)}", "multihop_fusion_top5": f"{mh5}/{len(CASES)}",
           "default_pinned_gated_qa100_hit1": f"{d_hit1}/{len(qa)}",
           "default_pinned_gated_qa100_hit5": f"{d_hit5}/{len(qa)}",
           "default_pinned_gated_multihop_top5": f"{d_mh5}/{len(CASES)}",
           "default_pinned_gated_no_answer_refused": f"{refused}/{len(no_answer)}",
           "entity_cache_chunks": f"{len(cache)}/{len(chunks)}",
           "distinct_entities": len({e for v in cache.values() for e in v}),
           "corpus_docs": len({c['doc_id'] for c in chunks}), "chunks": len(chunks)}
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    json.dump(rep, open("eval/regression_report.json", "w"), ensure_ascii=False, indent=2)
if __name__ == "__main__": main()
