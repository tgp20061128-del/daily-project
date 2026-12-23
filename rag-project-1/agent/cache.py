"""Semantic cache: exact + token-overlap similarity, saves LLM calls."""
import re
def _tokens(s): return set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", s.lower()))
class SemanticCache:
    def __init__(self, threshold=0.85):
        self.store = []; self.threshold = threshold; self.hits = 0; self.misses = 0
    def get(self, q):
        qt = _tokens(q)
        for cq, ans in self.store:
            ct = _tokens(cq)
            sim = len(qt & ct) / max(1, len(qt | ct))
            if sim >= self.threshold:
                self.hits += 1; return ans
        self.misses += 1; return None
    def put(self, q, ans): self.store.append((q, ans))
