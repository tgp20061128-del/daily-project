"""LLM entity extraction (Groq), batched 6 chunks/call, cache entities_cache.json.

Cache rule (fixed 2026-12-24): only chunks the provider actually answered
and that parsed are cached. A failed batch or a missing line stays out of
the cache so a resume retries it; an empty list in the cache therefore
means "answered, no entities", never "call failed". (The 2026-12-23 run
cached 3 failed batches as empty, silently dropping 18 of 99 chunks.)
"""
import json, os, re, time
CACHE = os.path.join(os.path.dirname(__file__), "entities_cache.json")
def extract_all(chunks, chat_fn=None):
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    todo = [c for c in chunks if c["chunk_id"] not in cache]
    if todo and chat_fn:
        failed = []
        for i in range(0, len(todo), 6):
            batch = todo[i:i+6]
            body = "\n\n".join(f"[{j}] {c['text'][:500]}" for j, c in enumerate(batch))
            prompt = ("从下面每段文本抽取实体（人名、机构、模型、技术）。每段一行，格式：编号: 实体1,实体2。只输出这些行。\n\n" + body)
            try:
                out = chat_fn([{"role": "user", "content": prompt}])
            except Exception as e:
                print("batch fail (not cached, will retry on resume)", e, flush=True)
                failed.extend(c["chunk_id"] for c in batch)
                continue
            answered = set()
            for line in out.splitlines():
                m = re.match(r"\[?(\d+)\]?\s*[:：]\s*(.*)", line.strip())
                if m and int(m.group(1)) < len(batch):
                    ents = [e.strip() for e in re.split(r"[,，、]", m.group(2)) if 1 < len(e.strip()) <= 30]
                    cache[batch[int(m.group(1))]["chunk_id"]] = ents
                    answered.add(int(m.group(1)))
            missing = [batch[j]["chunk_id"] for j in range(len(batch)) if j not in answered]
            if missing:
                print("lines missing (not cached, will retry on resume)", missing, flush=True)
                failed.extend(missing)
            json.dump(cache, open(CACHE, "w"), ensure_ascii=False, indent=1)
            print("done", min(i+6, len(todo)), "/", len(todo), flush=True)
            time.sleep(3)
        if failed:
            print(f"extract_all: {len(failed)} chunk(s) not extracted, left uncached for retry: {failed}", flush=True)
    return cache
