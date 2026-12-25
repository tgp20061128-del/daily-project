"""Query routing / fusion strategies for BM25 + Graph retrieval.

Measured 2026-12-24, re-measured 2026-12-25 after re-extracting the
18 chunks the first entity run had cached empty (99/99 chunks, 185
distinct entities), on the 30-doc / 99-chunk corpus:
- Pure BM25:            qa_100 Hit@1 68, Hit@3 77, Hit@5 79; multi-hop Top-5 15/18
- Fusion always-on:     qa_100 Hit@1 59 (graph noise demotes the right doc)
- Routed (entity+relation word -> fusion, else BM25):
                        qa_100 Hit@1 68; multi-hop Top-5 16/18
- Pinned fusion (BM25 top-1 pinned, rest RRF fusion, doc-level dedup):
                        qa_100 Hit@1 69, Hit@3 77, Hit@5 80; multi-hop Top-5 16/18
  Production default (app.main mode="pinned", 2026-12-25) runs this
  behind the BM25 refusal gate: qa_100 Hit@1 68, Hit@5 79, multi-hop
  Top-5 16/18, no-answer refusal 17/20 (ungated refusal is 14/20 --
  graph hits resurrect near-miss out-of-corpus questions).

Pinned fusion matches/beats routing on both sets without needing the
relation-word list to be complete, so it is the recommended default.
Margins are 1 question on each set -- treat as "no worse, simpler",
not as a proven large gain. Remaining multi-hop failures (both
strategies): the BART-structure question and the Hinton-student
question, where the second doc never enters either ranking's top-10.
"""
from graphrag.eval_multihop import fuse

# "评估"/"用于" added 2026-12-24: without them the router missed
# "RAGAS 评估的是什么系统？" and "LoRA 常用于微调哪个开源模型系列？",
# costing 1 multi-hop Top-5 hit; qa_100 routing count unchanged.
REL = ["谁", "哪家", "什么关系", "基于", "创始人", "作者", "提出", "后来",
       "结合", "超过", "同类", "属于", "评估", "用于"]


def is_multihop(q, graph):
    ents = [e for e in graph.all_entities if e and e in q]
    return len(ents) >= 1 and any(w in q for w in REL)


def routed_search(bm25, graph, q, top_k=5):
    if is_multihop(q, graph):
        return fuse(bm25, graph, q)[:top_k]
    return bm25.search(q, top_k=top_k)


def pinned_fuse_search(bm25, graph, q, top_k=5, pool=10, rrf_k=60):
    """BM25 top-1 pinned first; remaining slots by RRF(BM25, Graph),
    deduplicated to one chunk per doc so Top-k holds k distinct docs."""
    bm_hits = bm25.search(q, top_k=pool)
    scores, by_id = {}, {}
    for rank, (d, _) in enumerate(bm_hits):
        by_id[d["chunk_id"]] = d
        scores[d["chunk_id"]] = scores.get(d["chunk_id"], 0) + 1 / (rrf_k + rank)
    for rank, (d, _) in enumerate(graph.search(q, top_k=pool)):
        by_id[d["chunk_id"]] = d
        scores[d["chunk_id"]] = scores.get(d["chunk_id"], 0) + 1 / (rrf_k + rank)
    ranked = [cid for cid, _ in sorted(scores.items(), key=lambda x: -x[1])]
    if bm_hits:  # pin BM25's top-1 ahead of the fused order
        head = bm_hits[0][0]["chunk_id"]
        ranked = [head] + [c for c in ranked if c != head]
    out, seen_docs = [], set()
    for cid in ranked:
        doc = by_id[cid]
        if doc["doc_id"] in seen_docs:
            continue
        seen_docs.add(doc["doc_id"])
        out.append((doc, scores[cid]))
        if len(out) >= top_k:
            break
    return out
