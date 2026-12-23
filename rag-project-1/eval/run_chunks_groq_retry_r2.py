"""Round 2 retry: the 19 items still unscored after round 1, 2026-12-05.

Round 1 scored 35/54. Still unscored (19 items):
- (4,5): redirect crash (RuntimeError: redirect refused), 0 scored.
- (65,3): Groq calls hung/timed out, batch killed at the 1800s limit.
- (87,3): killed mid-run when the runner was stopped (endpoint degraded
  since ~06:39, two batches stalling back to back).
- (92,5), (97,3): never reached (runner stopped after the stalls).

Round 2: batches of <=3 items, 180s between batches, 900s per-batch
timeout (fail fast instead of burning 30 min on a stalled batch).
Output files get an _r2 suffix so they never clobber round-1 files.
Probe before each batch (same as round 1). Fake-file sha256 checked
at start and end. Manifest: groq_retry_manifest_r2.json.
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
MANIFEST_PATH = CHUNKS_DIR / "groq_retry_manifest_r2.json"
FAKE_FILE = BASE / "eval" / "results_ragas_answers.json"
FAKE_SHA256 = "9cce54b469c018ce044a76d349288128c0103f8be831018fb932605eb07f62b2"

REASONING_EFFORT = "low"
BATCHES = [(4, 3), (7, 2), (66, 2), (87, 3), (92, 3), (95, 2), (97, 3)]
PROBE_MAX_ATTEMPTS = 2
PROBE_WAIT_S = 120
CHUNK_GAP_S = 180
CHUNK_TIMEOUT_S = 900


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
    return CHUNKS_DIR / f"groq_retry_{start}_{limit}_r2.json"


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
    log(f"groq retry round 2: {len(BATCHES)} batches, "
        f"fake file sha256 {FAKE_SHA256[:12]}...")

    for job_i, (start, limit) in enumerate(BATCHES):
        key = f"{start}_{limit}"
        entry = manifest["batches"].get(key, {})
        if entry.get("status") == "done" and chunk_result(start, limit) is not None:
            log(f"{key}: already done, skipping")
            continue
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
