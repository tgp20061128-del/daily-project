from agent.cache import SemanticCache
def test_cache_hit_similar():
    c = SemanticCache(); c.put("什么是 RAG？", "检索增强生成")
    assert c.get("什么是RAG") == "检索增强生成" and c.hits == 1
def test_cache_miss():
    c = SemanticCache(); c.put("什么是 RAG？", "x")
    assert c.get("火星基地怎么样") is None
