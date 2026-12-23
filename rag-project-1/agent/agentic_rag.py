"""Agentic RAG: LLM decides each step - search / rewrite / answer / refuse.
Loop: plan -> tool(search_kb) -> observe -> decide again, max_steps guard.
Trace recorded for evaluation (steps, queries, refusal correctness).
"""
import json, re

AGENT_PROMPT = """你是 Agentic RAG 助手，可以用工具 search_kb 检索知识库。
每一步只输出一行，格式三选一：
SEARCH 检索词
ANSWER 最终回答（关键事实后标引用如 [doc_id:chunk_id]）
REFUSE
规则：没查过资料先 SEARCH；只要已检索结果里有能回答问题的相关资料，立刻用 ANSWER，不要为了更全面再检索；只有已检索结果完全不相关时，才换关键词再 SEARCH；检索 2 次仍无相关资料用 REFUSE。
只根据检索到的资料回答，不编造；禁止逐字复述原文、列举全部文档；最多检索 3 次。"""

def _parse(text):
    t = text.strip()
    if t.startswith("SEARCH"):
        return {"action": "search", "query": t[6:].strip() or "RAG"}
    if t.startswith("ANSWER"):
        return {"action": "answer", "answer": t[6:].strip()}
    return {"action": "refuse"}
    try: return json.loads(m.group(0))
    except Exception: return {"action": "refuse"}

class AgenticRAG:
    def __init__(self, search_fn, chat_fn, max_steps=5):
        self.search, self.chat, self.max_steps = search_fn, chat_fn, max_steps
    def ask(self, question):
        trace, history = [], []
        searches = 0; zero_streak = 0
        for step in range(self.max_steps):
            msgs = [{"role": "system", "content": AGENT_PROMPT},
                    {"role": "user", "content": f"问题：{question}\n已检索记录：\n" + "\n".join(history)}]
            for _try in range(3):
                try:
                    act = _parse(self.chat(msgs)); break
                except Exception:
                    act = {"action": "refuse"}
            trace.append({"step": step, **{k: act.get(k) for k in ("action", "query") if k in act}})
            if act.get("action") == "search" and searches < 3:
                searches += 1
                hits = self.search(act.get("query", question))
                obs = "\n".join(f"[{d['doc_id']}:{d['chunk_id']}] {d['text'][:300]}" for d, _ in hits) or "（无结果）"
                history.append(f"检索「{act.get('query')}」结果：\n{obs}")
                trace[-1]["hits"] = len(hits)
                zero_streak = zero_streak + 1 if not hits else 0
                if zero_streak >= 2:
                    return {"answer": "资料中没有相关内容。", "refused": True, "searches": searches, "trace": trace}
            elif act.get("action") == "answer":
                return {"answer": act.get("answer", ""), "refused": False, "searches": searches, "trace": trace}
            else:
                return {"answer": "资料中没有相关内容。", "refused": True, "searches": searches, "trace": trace}
        return {"answer": "资料中没有相关内容。", "refused": True, "searches": searches, "trace": trace}

def real_agent():
    from app.ingest import build_index
    from app.retrieval import BM25
    from app.groq_client import VaultGroqClient
    bm25 = BM25(build_index()); client = VaultGroqClient()
    return AgenticRAG(lambda q: bm25.search(q, top_k=5), client.chat)
