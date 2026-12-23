from graphrag.graph import GraphIndex, entities_in
CH = [{"doc_id": "a.md", "chunk_id": "a#0", "text": "BERT 基于 Transformer 编码器"},
      {"doc_id": "b.md", "chunk_id": "b#0", "text": "Transformer 由 Vaswani 提出"}]
def test_entities():
    assert "BERT" in entities_in("BERT 是什么")
def test_neighbor_expansion():
    g = GraphIndex(CH)
    hits = g.search("BERT", top_k=5)
    assert {d["doc_id"] for d, _ in hits} == {"a.md", "b.md"}  # b via Transformer neighbor
