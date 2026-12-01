"""Merge Groq full-run (low reasoning) chunk files into one file.

Reads eval/chunks/groq_full_low_<mode>_<start>.json (judge must be
llm), concatenates each mode's details in qa-file order, and
recomputes the aggregates from the per-item details -- faithfulness
and answer relevancy are re-averaged from the scored items, never
averaged across chunk means. n_scored / missed / errors / refusal
are summed across chunks and cross-checked against the detail
counts.

Output: eval/results_ragas_answers_groq_full_low_2026-12-01.json,
same schema as the smoke file (top level copied from it, except
judge_label, which is taken from the first chunk file so it records
reasoning_effort=low). Chunks missing from disk are listed as
pending -- their items are simply absent from the merge.

Also writes eval/chunks/groq_full_low_merge_summary.json (per-mode
aggregates, per-chunk table, pending list).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
CHUNKS_DIR = BASE / "eval" / "chunks"
TEMPLATE = BASE / "eval" / "results_ragas_answers_groq_smoke_2026-12-01.json"
OUT = BASE / "eval" / "results_ragas_answers_groq_full_low_2026-12-01.json"
SUMMARY_OUT = CHUNKS_DIR / "groq_full_low_merge_summary.json"
QA_PATH = BASE / "eval" / "qa_100.jsonl"
MODES = ["bm25", "bm25+rewrite"]
STARTS = list(range(0, 100, 10))


def mean_or_none(values):
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def main(chunks_dir=CHUNKS_DIR, out=OUT, summary_out=SUMMARY_OUT):
    qa_order = {json.loads(l)["id"]: i for i, l in
                enumerate(QA_PATH.read_text(encoding="utf-8").splitlines())
                if l.strip()}
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))

    merged_modes = {}
    per_chunk = []
    pending = []
    first_judge_label = None
    for mode in MODES:
        details = []
        sums = defaultdict(int)
        stopped_reasons = []
        for start in STARTS:
            path = chunks_dir / f"groq_full_low_{mode}_{start}.json"
            if not path.exists():
                pending.append({"mode": mode, "start": start,
                                "reason": "chunk file missing"})
                per_chunk.append({"mode": mode, "start": start,
                                  "status": "pending"})
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("judge") != "llm":
                raise ValueError(f"{path}: judge is {data.get('judge')!r}, "
                                 "refusing to merge non-llm numbers")
            if first_judge_label is None:
                # Chunk files record the real judge_label, including
                # reasoning_effort=low; the smoke template does not.
                first_judge_label = data.get("judge_label")
            m = data["modes"][mode]
            per_chunk.append({"mode": mode, "start": start, "status": "done",
                              "n_scored": m["n_scored"], "missed": m["missed"],
                              "errors": m["errors"],
                              "refusal": f"{m['refusal_correct']}/{m['refusal_total']}",
                              "stopped_early": m["stopped_early"]})
            for key in ("n_scored", "missed", "errors",
                        "refusal_correct", "refusal_total"):
                sums[key] += m[key]
            if m.get("stopped_early"):
                stopped_reasons.append(f"start={start}: {m.get('stop_reason')}")
            details.extend(m["details"])
        details.sort(key=lambda d: qa_order.get(d["id"], 10 ** 6))
        scored = [d for d in details if "faithfulness" in d]
        errored = [d for d in details if "error" in d]
        # Cross-checks: the summed counters must match the detail lists.
        assert sums["n_scored"] == len(scored), (
            f"{mode}: summed n_scored {sums['n_scored']} != "
            f"scored details {len(scored)}")
        assert sums["errors"] == len(errored), (
            f"{mode}: summed errors {sums['errors']} != "
            f"error details {len(errored)}")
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
        merged_modes[mode] = {
            "judge": "llm",
            "rewrite": mode.endswith("+rewrite"),
            "n_scored": sums["n_scored"],
            "missed": sums["missed"],
            "errors": sums["errors"],
            "refusal_correct": sums["refusal_correct"],
            "refusal_total": sums["refusal_total"],
            "stopped_early": bool(stopped_reasons),
            "stop_reason": "; ".join(stopped_reasons) if stopped_reasons else None,
            "faithfulness": mean_or_none([d["faithfulness"] for d in scored]),
            "answer_relevancy": mean_or_none([d["answer_relevancy"] for d in scored]),
            "per_category": per_cat,
            "details": details,
        }

    merged = {k: template[k] for k in
              ("method", "qa_file", "corpus", "top_k", "embedding",
               "judge", "judge_label", "sample", "definitions")}
    if first_judge_label is not None:
        merged["judge_label"] = first_judge_label
    merged["modes"] = merged_modes
    out.write_text(json.dumps(merged, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    summary = {
        "output": str(out),
        "per_mode": {mode: {k: m[k] for k in
                            ("n_scored", "missed", "errors",
                             "refusal_correct", "refusal_total",
                             "faithfulness", "answer_relevancy",
                             "stopped_early", "stop_reason")}
                     for mode, m in merged_modes.items()},
        "per_chunk": per_chunk,
        "pending": pending,
    }
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps(summary["per_mode"], ensure_ascii=False, indent=2))
    print(f"pending chunks: {len(pending)}")
    for p in pending:
        print(f"  pending: {p['mode']}@{p['start']} ({p['reason']})")
    print(f"wrote {out}")
    print(f"wrote {summary_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks-dir", default=str(CHUNKS_DIR))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--summary-out", default=str(SUMMARY_OUT))
    args = parser.parse_args()
    main(chunks_dir=Path(args.chunks_dir), out=Path(args.out),
         summary_out=Path(args.summary_out))
