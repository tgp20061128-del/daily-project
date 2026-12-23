"""LLM entity extraction (Groq), batched 6 chunks/call, cache entities_cache.json."""
import json, os, re, time
CACHE = os.path.join(os.path.dirname(__file__), "entities_cache.json")
def extract_all(chunks, chat_fn=None):
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    todo = [c for c in chunks if c["chunk_id"] not in cache]
    if todo and chat_fn:
        for i in range(0, len(todo), 6):
            batch = todo[i:i+6]
            body = "\n\n".join(f"[{j}] {c['text'][:500]}" for j, c in enumerate(batch))
            prompt = ("从下面每段文本抽取实体（人名、机构、模型、技术）。每段一行，格式：编号: 实体1,实体2。只输出这些行。\n\n" + body)
            try:
                out = chat_fn([{"role": "user", "content": prompt}])
            except Exception as e:
                print("batch fail", e); out = ""
            for line in out.splitlines():
                m = re.match(r"\[?(\d+)\]?\s*[:：]\s*(.*)", line.strip())
                if m and int(m.group(1)) < len(batch):
                    ents = [e.strip() for e in re.split(r"[,，、]", m.group(2)) if 1 < len(e.strip()) <= 30]
                    cache[batch[int(m.group(1))]["chunk_id"]] = ents
            for c in batch: cache.setdefault(c["chunk_id"], [])
            json.dump(cache, open(CACHE, "w"), ensure_ascii=False, indent=1)
            print("done", min(i+6, len(todo)), "/", len(todo), flush=True)
            time.sleep(3)
    return cache
