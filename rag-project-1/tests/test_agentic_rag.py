import json
from agent.agentic_rag import AgenticRAG
HITS = [({"doc_id": "01-rag-intro.md", "chunk_id": "c1", "text": "RAG 是检索增强生成。"}, 1.0)]
def test_search_then_answer():
    replies = iter(["SEARCH RAG",
                    "ANSWER 检索增强生成 [01-rag-intro.md:c1]"])
    r = AgenticRAG(lambda q: HITS, lambda m: next(replies)).ask("什么是 RAG？")
    assert not r["refused"] and r["searches"] == 1 and "检索增强" in r["answer"]
def test_refuse_when_no_hits():
    replies = iter(["SEARCH 火星",
                    "REFUSE"])
    r = AgenticRAG(lambda q: [], lambda m: next(replies)).ask("火星基地？")
    assert r["refused"] and r["searches"] == 1
def test_search_cap():
    r = AgenticRAG(lambda q: HITS, lambda m: "SEARCH x").ask("q")
    assert r["refused"] and r["searches"] == 3
def test_two_zero_hits_refuse():
    r = AgenticRAG(lambda q: [], lambda m: "SEARCH x").ask("火星？")
    assert r["refused"] and r["searches"] == 2
