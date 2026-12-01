#!/bin/bash
# Retry the 3 items that timed out in the Groq smoke run (2026-12-01),
# then merge their results back into the smoke file.
# Each retry writes its own file: the eval driver overwrites a mode entry
# instead of merging, so retries must never share the smoke file.
# Run from the rag-project-1 directory.
set -u
cd "$(dirname "$0")/.."   # script lives in eval/; project root is one level up
PY=.venv/bin/python
EVAL="eval/results_ragas_answers_groq_smoke_2026-12-01.json"
for spec in "cross-01 4" "cross-03 6" "multi-02 9"; do
  set -- $spec
  echo "=== retry $1 (start=$2) ==="
  $PY -m app.ragas_eval --answer-metrics --judge llm --client vault-groq \
    --start "$2" --limit 1 --modes bm25 --no-rewrite \
    --answers-out "eval/results_ragas_answers_groq_retry_$1_2026-12-01.json" 2>&1 | tail -3
done
echo "=== merging retries into smoke file ==="
$PY - "$EVAL" << 'EOF'
import json, sys
from pathlib import Path
smoke_path = Path(sys.argv[1])
merged_path = smoke_path.with_name(smoke_path.stem + "_merged.json")
data = json.loads(smoke_path.read_text(encoding="utf-8"))
details = {d["id"]: d for d in data["modes"]["bm25"]["details"]}
for retry_file in sorted(Path("eval").glob("results_ragas_answers_groq_retry_*_2026-12-01.json")):
    r = json.loads(retry_file.read_text(encoding="utf-8"))
    for d in r["modes"]["bm25"]["details"]:
        details[d["id"]] = d
        print("merged", d["id"], "error" if "error" in d else "scored")
scored = [d for d in details.values() if "error" not in d]
errors = [d for d in details.values() if "error" in d]
def mean(key):
    vals = [d[key] for d in scored if d.get(key) is not None]
    return round(sum(vals) / len(vals), 4) if vals else None
per_category = {}
for d in scored:
    per_category.setdefault(d["category"], {"faithfulness": [], "answer_relevancy": []})
    per_category[d["category"]]["faithfulness"].append(d["faithfulness"])
    per_category[d["category"]]["answer_relevancy"].append(d["answer_relevancy"])
mode = data["modes"]["bm25"]
mode["n_scored"] = len(scored)
mode["errors"] = len(errors)
mode["faithfulness"] = mean("faithfulness")
mode["answer_relevancy"] = mean("answer_relevancy")
mode["per_category"] = {
    cat: {"n": len(v["faithfulness"]),
          "faithfulness": round(sum(v["faithfulness"]) / len(v["faithfulness"]), 4),
          "answer_relevancy": round(sum(v["answer_relevancy"]) / len(v["answer_relevancy"]), 4)}
    for cat, v in sorted(per_category.items())
}
mode["details"] = [details[k] for k in sorted(details)]
data["merged_from_retries"] = "3 timed-out items retried 2026-12-01; error entries replaced by retry results where scored"
merged_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"merged: n={mode['n_scored']} errors={mode['errors']} "
      f"faithfulness={mode['faithfulness']} answer_relevancy={mode['answer_relevancy']}")
print("wrote", merged_path)
EOF
