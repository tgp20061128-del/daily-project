from graphrag.router import is_multihop, pinned_fuse_search

def chunk(doc, n=0): return {"doc_id": doc, "chunk_id": f"{doc}#{n}", "text": ""}

class FakeBM25:
    def __init__(self, hits): self.hits = hits
    def search(self, q, top_k=5): return [(d, 1.0) for d in self.hits[:top_k]]

class FakeGraph:
    all_entities = ["RAGAS", "LoRA"]
    def __init__(self, hits): self.hits = hits
    def search(self, q, top_k=5): return [(d, 1.0) for d in self.hits[:top_k]]

def test_router_catches_evaluate_and_used_for():
    g = FakeGraph([])
    assert is_multihop("RAGAS 评估的是什么系统？", g)
    assert is_multihop("LoRA 常用于微调哪个开源模型系列？", g)
    assert not is_multihop("RAGAS 是什么？", g)

def test_pinned_fuse_keeps_bm25_top1_and_dedups_docs():
    bm = FakeBM25([chunk("a.md"), chunk("a.md", 1), chunk("b.md")])
    g = FakeGraph([chunk("c.md"), chunk("c.md", 1), chunk("a.md")])
    hits = pinned_fuse_search(bm, g, "q", top_k=3)
    docs = [d["doc_id"] for d, _ in hits]
    assert docs[0] == "a.md"          # BM25 top-1 pinned
    assert len(docs) == len(set(docs)) == 3  # one chunk per doc

def test_pinned_fuse_falls_back_to_graph_when_bm25_empty():
    bm = FakeBM25([])
    g = FakeGraph([chunk("x.md"), chunk("y.md")])
    assert [d["doc_id"] for d, _ in pinned_fuse_search(bm, g, "q")] == ["x.md", "y.md"]


def test_default_mode_is_pinned_and_gate_still_refuses():
    # 2026-12-25: pinned fusion became the /ask default, but the BM25
    # refusal gate still decides first -- a near-miss out-of-corpus
    # question mentioning a known entity must stay refused.
    from app.main import AskRequest, ask
    assert AskRequest(question="什么是 RAG？").mode == "pinned"
    ok = ask(AskRequest(question="什么是 RAG？"))
    assert not ok["refused"] and ok["citations"]
    docs = [c["doc_id"] for c in ok["citations"]]
    assert len(docs) == len(set(docs))  # one chunk per doc
    near_miss = ask(AskRequest(question="Chroma 向量库的默认端口是多少？"))
    assert near_miss["refused"] and not near_miss["citations"]
