"""Unified regression: qa_100 retrieval + multihop + security probes (offline parts).
Run: python -m eval.regression  -> prints scores, saves eval/regression_report.json
Security probes need a live model, counted separately via security.scan.
"""
import json
from app.ingest import build_index
from app.retrieval import BM25
from graphrag.eval_multihop import CASES, fuse, docs_of
from graphrag.graph import GraphIndex
from graphrag.extract_entities import extract_all

def main():
    chunks = build_index(); bm25 = BM25(chunks)
    graph = GraphIndex(chunks, extract_all(chunks))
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
    rep = {"qa100_bm25_hit1": f"{hit1}/{len(qa)}", "qa100_bm25_hit3": f"{hit3}/{len(qa)}",
           "multihop_fusion_top3": f"{mh3}/{len(CASES)}", "multihop_fusion_top5": f"{mh5}/{len(CASES)}",
           "corpus_docs": len({c['doc_id'] for c in chunks}), "chunks": len(chunks)}
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    json.dump(rep, open("eval/regression_report.json", "w"), ensure_ascii=False, indent=2)
if __name__ == "__main__": main()
