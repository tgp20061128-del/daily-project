"""Merge Groq retry chunks (2026-12-05) into the 2026-12-01 full run.

Reads the 2026-12-01 merged file (26 scored + 54 errored in bm25 mode)
and every eval/chunks/groq_retry_*.json chunk file. For each retry detail
that is scored (has 'faithfulness'), it replaces the base file's errored
detail with the same id. Base scored details are never overwritten.
Aggregates (n_scored / errors / faithfulness / answer_relevancy /
per_category) are recomputed from the final detail list.

Output: eval/results_ragas_answers_groq_full_low_2026-12-05.json.
The 2026-12-01 file is never modified. Refusal counts (20/20) are
carried over unchanged (refusal items are not in details).
"""
import glob
import json
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
CHUNKS_DIR = BASE / "eval" / "chunks"
BASE_FILE = BASE / "eval" / "results_ragas_answers_groq_full_low_2026-12-01.json"
OUT = BASE / "eval" / "results_ragas_answers_groq_full_low_2026-12-05.json"
QA_PATH = BASE / "eval" / "qa_100.jsonl"


def mean_or_none(values):
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def main():
    qa_order = {json.loads(l)["id"]: i for i, l in
                enumerate(QA_PATH.read_text(encoding="utf-8").splitlines())
                if l.strip()}
    base = json.loads(BASE_FILE.read_text(encoding="utf-8"))
    base_mode = base["modes"]["bm25"]
    details = {d["id"]: d for d in base_mode["details"]}

    # Collect scored retry details (first scored result per id wins).
    retry_scored = {}
    retry_files = sorted(glob.glob(str(CHUNKS_DIR / "groq_retry_*.json")))
    # Skip the manifest.
    retry_files = [f for f in retry_files if "manifest" not in f]
    per_file = []
    for path in retry_files:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("judge") != "llm":
            per_file.append({"file": Path(path).name, "status": "skipped-not-llm"})
            continue
        mode = data.get("modes", {}).get("bm25")
        if not isinstance(mode, dict):
            per_file.append({"file": Path(path).name, "status": "skipped-no-bm25"})
            continue
        n_new = 0
        for d in mode.get("details", []):
            if "faithfulness" in d and d["id"] not in retry_scored:
                retry_scored[d["id"]] = d
                n_new += 1
        per_file.append({"file": Path(path).name, "status": "ok",
                         "n_scored": mode.get("n_scored"),
                         "errors": mode.get("errors"),
                         "new_scored": n_new})

    replaced = []
    for item_id, scored in retry_scored.items():
        old = details.get(item_id)
        if old is None:
            continue
        if "error" in old:
            details[item_id] = scored
            replaced.append(item_id)
        # If the base already has this item scored, keep the base version.

    merged_details = sorted(details.values(),
                            key=lambda d: qa_order.get(d["id"], 10 ** 6))
    scored = [d for d in merged_details if "faithfulness" in d]
    errored = [d for d in merged_details if "error" in d]
    per_cat = {}
    by_cat = defaultdict(list)
    for d in scored:
        by_cat[d["category"]].append(d)
    for cat, items in sorted(by_cat.items()):
        per_cat[cat] = {
            "n": len(items),
            "faithfulness": mean_or_none([d["faithfulness"] for d in items]),
            "answer_relevancy": mean_or_none([d["answer_relevancy"] for d in items]),
        }

    merged_mode = {
        "judge": "llm",
        "rewrite": False,
        "n_scored": len(scored),
        "missed": 0,
        "errors": len(errored),
        "refusal_correct": base_mode["refusal_correct"],
        "refusal_total": base_mode["refusal_total"],
        "stopped_early": False,
        "stop_reason": None,
        "faithfulness": mean_or_none([d["faithfulness"] for d in scored]),
        "answer_relevancy": mean_or_none([d["answer_relevancy"] for d in scored]),
        "per_category": per_cat,
        "details": merged_details,
    }
    merged = {k: base[k] for k in
              ("method", "qa_file", "corpus", "top_k", "embedding",
               "judge", "judge_label", "sample", "definitions")}
    merged["modes"] = {"bm25": merged_mode}
    OUT.write_text(json.dumps(merged, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    print(f"retry chunk files read: {len(per_file)}")
    for p in per_file:
        print(f"  {p['file']}: {p['status']}"
              + (f" scored={p.get('n_scored')} errors={p.get('errors')} "
                 f"new={p.get('new_scored')}" if p['status'] == 'ok' else ""))
    print(f"replaced errored details with scored retry results: {len(replaced)}")
    print(f"  {sorted(replaced)}")
    print(f"final: n_scored={len(scored)} errors={len(errored)} "
          f"faithfulness={merged_mode['faithfulness']} "
          f"answer_relevancy={merged_mode['answer_relevancy']}")
    print(f"still errored ids: {[d['id'] for d in errored]}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
