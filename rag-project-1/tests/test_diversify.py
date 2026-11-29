"""Tests for per-document diversification of Top-k selection.

A deep document must not fill the whole answer window by itself and
crowd out a thin document that holds the answer (the cross_doc failures
cross-01/02/03 on the 100-item set). The cap is applied after the
refusal gate, never changes Top-1, and never shortens the result.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.retrieval import BM25, HybridRetriever, diversify_ranking


def _doc(doc_id, chunk_id):
    return {"doc_id": doc_id, "chunk_id": chunk_id, "text": ""}


class TestDiversifyRanking(unittest.TestCase):
    def test_caps_a_dominating_document(self):
        ranked = [(_doc("deep.md", f"deep.md#{i}"), 1.0 - 0.1 * i) for i in range(3)]
        ranked.append((_doc("thin.md", "thin.md#0"), 0.5))
        out = diversify_ranking(ranked, top_k=3, max_per_doc=2)
        self.assertEqual([d["doc_id"] for d, _ in out], ["deep.md", "deep.md", "thin.md"])

    def test_default_is_one_chunk_per_document(self):
        # Shipped default (MAX_CHUNKS_PER_DOC = 1): the answer window
        # always spans distinct documents.
        ranked = [(_doc("deep.md", f"deep.md#{i}"), 1.0 - 0.1 * i) for i in range(3)]
        ranked.append((_doc("thin.md", "thin.md#0"), 0.5))
        out = diversify_ranking(ranked, top_k=3)
        self.assertEqual([d["doc_id"] for d, _ in out], ["deep.md", "thin.md", "deep.md"])

    def test_top1_never_changes(self):
        ranked = [(_doc("deep.md", f"deep.md#{i}"), 1.0 - 0.1 * i) for i in range(4)]
        out = diversify_ranking(ranked, top_k=3)
        self.assertEqual(out[0][0]["chunk_id"], "deep.md#0")

    def test_fill_back_when_too_few_distinct_docs(self):
        # Only one document exists: the result must not shrink.
        ranked = [(_doc("only.md", f"only.md#{i}"), 1.0 - 0.1 * i) for i in range(4)]
        out = diversify_ranking(ranked, top_k=3)
        self.assertEqual(len(out), 3)
        self.assertEqual([d["chunk_id"] for d, _ in out], ["only.md#0", "only.md#1", "only.md#2"])

    def test_max_per_doc_one_is_one_chunk_per_document(self):
        ranked = [(_doc("a.md", "a.md#0"), 0.9), (_doc("a.md", "a.md#1"), 0.8),
                  (_doc("b.md", "b.md#0"), 0.7), (_doc("c.md", "c.md#0"), 0.6)]
        out = diversify_ranking(ranked, top_k=3, max_per_doc=1)
        self.assertEqual([d["doc_id"] for d, _ in out], ["a.md", "b.md", "c.md"])

    def test_empty_and_short_inputs(self):
        self.assertEqual(diversify_ranking([], top_k=3), [])
        ranked = [(_doc("a.md", "a.md#0"), 0.9)]
        self.assertEqual(diversify_ranking(ranked, top_k=3), ranked)

    def test_no_cap_when_everything_already_diverse(self):
        ranked = [(_doc(f"d{i}.md", f"d{i}.md#0"), 1.0 - 0.1 * i) for i in range(3)]
        self.assertEqual(diversify_ranking(ranked, top_k=3), ranked)


class FakeStore:
    """Vector store stub returning a fixed chunk ranking."""

    def __init__(self, ranking):
        self.ranking = ranking

    def search_indices(self, query, top_k=5, history=None):
        return [(i, float(r)) for r, i in enumerate(self.ranking[:top_k])]


class TestDiversifyIntegration(unittest.TestCase):
    # One deep document (3 chunks, high term frequency) and one thin
    # document (1 chunk) on the same topic. Without diversification the
    # deep document fills Top-3; with it, the thin document is promoted.
    DOCS = [
        {"doc_id": "deep.md", "chunk_id": "deep.md#0", "text": "混合检索优势 混合检索优势"},
        {"doc_id": "deep.md", "chunk_id": "deep.md#1", "text": "混合检索优势 混合检索优势"},
        {"doc_id": "deep.md", "chunk_id": "deep.md#2", "text": "混合检索优势 混合检索优势"},
        {"doc_id": "thin.md", "chunk_id": "thin.md#0", "text": "混合检索优势 评测方法"},
    ]

    def test_bm25_promotes_thin_document(self):
        bm25 = BM25(self.DOCS)
        plain = bm25.search("混合检索有什么优势", top_k=3, diversify=False)
        self.assertEqual([d["doc_id"] for d, _ in plain], ["deep.md", "deep.md", "deep.md"])
        fixed = bm25.search("混合检索有什么优势", top_k=3)
        # Default cap is one chunk per document: the thin document is
        # promoted to slot 2, and the third slot is filled back from the
        # deep document (never shorter than the plain Top-k).
        self.assertEqual([d["doc_id"] for d, _ in fixed], ["deep.md", "thin.md", "deep.md"])
        self.assertEqual(fixed[0][0]["chunk_id"], plain[0][0]["chunk_id"])  # Top-1 unchanged

    def test_bm25_cap_two_keeps_two_chunks_from_top_doc(self):
        bm25 = BM25(self.DOCS)
        fixed = bm25.search("混合检索有什么优势", top_k=3, max_per_doc=2)
        self.assertEqual([d["doc_id"] for d, _ in fixed], ["deep.md", "deep.md", "thin.md"])

    def test_hybrid_promotes_thin_document(self):
        bm25 = BM25(self.DOCS)
        hybrid = HybridRetriever(bm25, FakeStore([0, 1, 2, 3]), self.DOCS)
        fixed = hybrid.search("混合检索有什么优势", top_k=3)
        self.assertEqual([d["doc_id"] for d, _ in fixed], ["deep.md", "thin.md", "deep.md"])

    def test_gate_still_refuses_with_diversify_on(self):
        # The gate reads the pre-diversification Top-1, so an out-of-corpus
        # question is still refused even though diversification is on.
        bm25 = BM25(self.DOCS)
        self.assertEqual(bm25.search("量子计算机超导芯片", top_k=3), [])


class OrderReranker:
    """Fake reranker: scores candidates by their input order (first best)."""

    def rerank(self, query, candidates):
        return [(d, float(len(candidates) - i)) for i, (d, _) in enumerate(candidates)]


class TestDiversifyRerank(unittest.TestCase):
    DOCS = TestDiversifyIntegration.DOCS

    def test_reranked_list_is_diversified(self):
        bm25 = BM25(self.DOCS)
        hybrid = HybridRetriever(bm25, FakeStore([0, 1, 2, 3]), self.DOCS)
        plain = hybrid.search_with_rerank("混合检索有什么优势", top_k=3, candidate_k=4,
                                          reranker=OrderReranker(), diversify=False)
        self.assertEqual([d["doc_id"] for d, _ in plain], ["deep.md", "deep.md", "deep.md"])
        fixed = hybrid.search_with_rerank("混合检索有什么优势", top_k=3, candidate_k=4,
                                          reranker=OrderReranker())
        self.assertEqual([d["doc_id"] for d, _ in fixed], ["deep.md", "thin.md", "deep.md"])


if __name__ == "__main__":
    unittest.main()
