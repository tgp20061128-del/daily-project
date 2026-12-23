"""Production fusion retrieval: BM25 + Graph RRF, optional BGE rerank."""
from graphrag.eval_multihop import fuse
def fusion_search(bm25, graph, query, top_k=5, reranker=None):
    hits = fuse(bm25, graph, query)
    if reranker:
        hits = reranker.rerank(query, hits)
    return hits[:top_k]
