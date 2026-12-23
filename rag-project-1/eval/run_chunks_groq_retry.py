"""Retry the 54 failed Groq answer-side eval items in small batches, 2026-12-05.

Why: the 2026-12-01 full run scored 26/80; the other 54 items all failed
with RemoteDisconnected (Groq drops the connection after ~12 consecutive
calls in a chunk). Connection-error retries + 5s call delay did NOT fix
it, and the relay route is NOT an option for judging (probe 2026-12-05:
faithfulness judge on Qwen returned an empty answer after 133.5s).
So: re-run only the failed indices, 5 items per batch, 60s between
batches, then retry the still-failed items in smaller batches.

Rules (same as the 2026-12-01 full run):
- Each batch writes its own file eval/chunks/groq_retry_<start>_<limit>.json.
- eval/results_ragas_answers.json (fake-judge file) is NEVER written: its
  sha256 is recorded at start and re-checked at the end; the run aborts
  if it ever differs. Expected: 9cce54b469c018ce044a76d349288128c0103f8be831018fb932605eb07f62b2.
- Probe: one VaultGroqClient call (low reasoning) before each batch.
  Failure -> wait 120s, retry once; 2 failures -> batch is "pending",
  move on. An empty answer still proves the endpoint responds, so it
  counts as a pass. Only connection/HTTP failures count as down.
- A batch that scores 0 is recorded as done (its items go to the retry
  phase, they are NOT re-run in this round).
- Resume-safe: a batch with status "done" and a valid output file is
  skipped on restart; the manifest is rewritten after every batch.
- Client is vault-groq (the --client choices have no plain "groq").

Progress: eval/chunks/groq_retry_manifest.json (+ this stdout log).
Merge afterwards with eval/merge_groq_retry.py into
eval/results_ragas_answers_groq_full_low_2026-12-05.json.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

CHUNKS_DIR = BASE / "eval" / "chunks"
MANIFEST_PATH = CHUNKS_DIR / "groq_retry_manifest.json"
FAKE_FILE = BASE / "eval" / "results_ragas_answers.json"
FAKE_SHA256 = "9cce54b469c018ce044a76d349288128c0103f8be831018fb932605eb07f62b2"

REASONING_EFFORT = "low"
# Failed ranges (indices into qa_100.jsonl) split into batches of <=5.
BATCHES = [(4, 5), (9, 1), (17, 3), (22, 5), (27, 3), (33, 3), (37, 3),
           (42, 5), (47, 3), (52, 5), (57, 3), (63, 1), (65, 3), (87, 3),
           (92, 5), (97, 3)]
PROBE_MAX_ATTEMPTS = 2
PROBE_WAIT_S = 120
CHUNK_GAP_S = 60
CHUNK_TIMEOUT_S = 1800


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def probe():
    """One vault Groq call. Returns (ok, detail)."""
    from app.generate import LLMError
    from app.groq_client import VaultGroqClient

    client = VaultGroqClient(reasoning_effort=REASONING_EFFORT)
    try:
        out = client.chat([{"role": "user", "content": "ping"}], max_tokens=32)
        return True, f"answered: {str(out)[:40]!r}"
    except LLMError as e:
        if "空答案" in str(e):
            return True, "answered but empty (endpoint is up)"
        return False, str(e)[:200]
    except Exception as e:  # noqa: BLE001 - probe must never crash the run
        return False, f"{type(e).__name__}: {e}"[:200]


def chunk_out_path(start, limit):
    return CHUNKS_DIR / f"groq_retry_{start}_{limit}.json"


def chunk_result(start, limit):
    """Read a finished batch file; None if missing/invalid."""
    path = chunk_out_path(start, limit)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if data.get("judge") != "llm":
        return None
    mode_data = data.get("modes", {}).get("bm25")
    if not isinstance(mode_data, dict):
        return None
    return {
        "n_scored": mode_data.get("n_scored"),
        "missed": mode_data.get("missed"),
        "errors": mode_data.get("errors"),
        "refusal_correct": mode_data.get("refusal_correct"),
        "refusal_total": mode_data.get("refusal_total"),
        "stopped_early": mode_data.get("stopped_early"),
        "stop_reason": mode_data.get("stop_reason"),
    }


def run_batch(start, limit):
    """Run one batch as a subprocess. Returns (status, result_dict)."""
    out = chunk_out_path(start, limit)
    cmd = [sys.executable, "-m", "app.ragas_eval", "--answer-metrics",
           "--judge", "llm", "--client", "vault-groq", "--modes", "bm25",
           "--start", str(start), "--limit", str(limit),
           "--no-rewrite", "--answers-out", str(out),
           "--reasoning-effort", REASONING_EFFORT]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True,
                              timeout=CHUNK_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return "failed", {"error": f"batch timed out after {CHUNK_TIMEOUT_S}s",
                          "seconds": round(time.time() - t0, 1)}
    seconds = round(time.time() - t0, 1)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-500:]
        return "failed", {"error": f"exit {proc.returncode}: {tail}",
                          "seconds": seconds}
    result = chunk_result(start, limit)
    if result is None:
        return "failed", {"error": "batch exited 0 but output file is "
                                   "missing/invalid", "seconds": seconds}
    result["seconds"] = seconds
    return "done", result


def load_manifest():
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "fake_file_sha256_at_start": sha256(FAKE_FILE),
            "batches": {}}


def save_manifest(manifest):
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")


def main():
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    manifest.setdefault("started_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    manifest["fake_file_sha256_at_start"] = sha256(FAKE_FILE)
    if manifest["fake_file_sha256_at_start"] != FAKE_SHA256:
        log(f"ERROR: fake file sha256 mismatch at start: "
            f"{manifest['fake_file_sha256_at_start']}")
        return
    run_started = time.time()
    log(f"groq retry run: {len(BATCHES)} batches, "
        f"fake file sha256 {FAKE_SHA256[:12]}...")

    for job_i, (start, limit) in enumerate(BATCHES):
        key = f"{start}_{limit}"
        entry = manifest["batches"].get(key, {})
        if entry.get("status") == "done" and chunk_result(start, limit) is not None:
            log(f"{key}: already done, skipping")
            continue
        # --- probe (max 2 attempts, 120 s apart) ---
        ok, detail = False, ""
        for attempt in range(1, PROBE_MAX_ATTEMPTS + 1):
            ok, detail = probe()
            log(f"{key}: probe attempt {attempt}: {detail}")
            if ok:
                break
            if attempt < PROBE_MAX_ATTEMPTS:
                log(f"{key}: probe failed, waiting {PROBE_WAIT_S}s")
                time.sleep(PROBE_WAIT_S)
        if not ok:
            manifest["batches"][key] = {
                "status": "pending", "start": start, "limit": limit,
                "probe": detail,
                "at": time.strftime("%Y-%m-%d %H:%M:%S")}
            save_manifest(manifest)
            log(f"{key}: PENDING (probe failed 2x), moving on")
            if job_i < len(BATCHES) - 1:
                time.sleep(CHUNK_GAP_S)
            continue
        # --- run the batch (no retries of a finished batch in this round) ---
        status, result = run_batch(start, limit)
        manifest["batches"][key] = {
            "status": status, "start": start, "limit": limit,
            "at": time.strftime("%Y-%m-%d %H:%M:%S"), **result}
        save_manifest(manifest)
        log(f"{key}: {status} {result}")
        if job_i < len(BATCHES) - 1:
            time.sleep(CHUNK_GAP_S)

    manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest["total_seconds"] = round(time.time() - run_started, 1)
    manifest["fake_file_sha256_at_end"] = sha256(FAKE_FILE)
    save_manifest(manifest)
    log(f"all batches processed in {manifest['total_seconds']}s")
    if manifest["fake_file_sha256_at_end"] != FAKE_SHA256:
        log("ERROR: fake file changed during the run!")
    else:
        log("fake file untouched (sha256 matches)")


if __name__ == "__main__":
    main()
