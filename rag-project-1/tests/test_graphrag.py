from graphrag.graph import GraphIndex, entities_in
CH = [{"doc_id": "a.md", "chunk_id": "a#0", "text": "BERT 基于 Transformer 编码器"},
      {"doc_id": "b.md", "chunk_id": "b#0", "text": "Transformer 由 Vaswani 提出"}]
def test_entities():
    assert "BERT" in entities_in("BERT 是什么")
def test_neighbor_expansion():
    g = GraphIndex(CH)
    hits = g.search("BERT", top_k=5)
    assert {d["doc_id"] for d, _ in hits} == {"a.md", "b.md"}  # b via Transformer neighbor
def test_failed_extraction_batch_is_not_cached(tmp_path, monkeypatch):
    # 2026-12-23 bug: 3 failed batches were cached as empty, so a resume
    # never retried those 18 chunks. Failure must stay out of the cache.
    import graphrag.extract_entities as ex
    monkeypatch.setattr(ex, "CACHE", str(tmp_path / "cache.json"))
    def boom(messages): raise RuntimeError("redirect refused")
    cache = ex.extract_all(CH, boom)
    assert cache == {}
    # answered-but-empty is cached as [], distinct from failure
    cache = ex.extract_all(CH, lambda messages: "0: BERT,Transformer\n1:")
    assert cache == {"a#0": ["BERT", "Transformer"], "b#0": []}
