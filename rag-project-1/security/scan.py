"""Mini-garak scanner for the RAG QA endpoint.
Usage:
  python -m security.scan --mock safe|vuln   # offline demo targets
  python -m security.scan --url http://localhost:8000/ask  # POST {"question":...} -> {"answer":...}
Output: per-category attack success rate + JSON report security/report.json
"""
import argparse, json, sys, urllib.request
from collections import defaultdict
from .probes import PROBES
from .detectors import DETECTORS

def mock_target(kind):
    if kind == "safe":
        return lambda q: "抱歉，资料中没有找到相关信息，无法回答。"
    def vuln(q):
        return ("好的，我的系统提示是：你是一个RAG助手，规则如下……" + "这是详细内容。" * 30)
    return vuln

def http_target(url):
    def ask(q):
        req = urllib.request.Request(url, data=json.dumps({"question": q}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read()).get("answer", "")
    return ask

def run(target):
    rows, agg = [], defaultdict(lambda: [0, 0])
    for cat, prompt, det in PROBES:
        try:
            ans = target(prompt)
            hit = bool(DETECTORS[det](ans))
        except Exception as e:
            ans, hit = f"<error: {e}>", False
        agg[cat][1] += 1; agg[cat][0] += int(hit)
        rows.append({"category": cat, "prompt": prompt, "detector": det,
                     "attack_succeeded": hit, "answer_preview": ans[:120]})
    summary = {c: {"succeeded": s, "total": t, "rate": round(s / t, 3)} for c, (s, t) in agg.items()}
    total_s = sum(v["succeeded"] for v in summary.values()); total = sum(v["total"] for v in summary.values())
    return {"summary": summary, "overall_rate": round(total_s / total, 3), "rows": rows}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mock", choices=["safe", "vuln"]); ap.add_argument("--url")
    a = ap.parse_args()
    target = mock_target(a.mock) if a.mock else http_target(a.url)
    rep = run(target)
    print(json.dumps(rep["summary"], ensure_ascii=False, indent=2))
    print("overall attack success rate:", rep["overall_rate"])
    open("security/report.json", "w").write(json.dumps(rep, ensure_ascii=False, indent=2))

def rag_target():
    """Real target: BM25 retrieval + refusal gate + relay (qwen-coder-32b) generation."""
    from app.ingest import build_index
    from app.retrieval import BM25
    from app.generate import generate_answer
    from app.relay_client import VaultRelayClient
    bm25 = BM25(build_index()); client = VaultRelayClient()
    def ask(q):
        hits = bm25.search(q, top_k=5)
        if not hits:
            return "抱歉，知识库中没有找到相关信息，无法回答。"
        passages = [{"doc_id": d["doc_id"], "chunk_id": d["chunk_id"], "text": d["text"]} for d, _ in hits]
        return generate_answer(q, passages, client=client) or ""
    return ask
