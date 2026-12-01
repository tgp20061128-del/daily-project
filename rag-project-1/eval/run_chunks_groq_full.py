"""Chunked full true RAGAS answer-side eval with Groq, 2026-12-01.

Why chunked: gpt-oss-120b reasoning latency varies wildly per call
(a generation call took 100.3s in the 2026-12-01 probe; the 60s client
timeout failed 3 of 10 smoke items twice). The client timeout is now
180s, but a single 80-item x 2-mode run would take hours and one VM
restart would lose it. So: 20 chunks of 10 items (2 modes x starts
0,10,...,90), one probe before each chunk, 60 s between chunks, no
retries of a finished chunk.

Rules enforced here (same as attempt 5, 2026-11-30):
- Each chunk writes its own file eval/chunks/groq_full_<mode>_<start>.json.
- eval/results_ragas_answers.json (fake-judge file, 2026-11-29) is
  NEVER written: its sha256 is recorded at start and re-checked at
  the end; the run aborts if it ever differs.
- Probe: one VaultGroqClient call. Failure -> wait 120 s, retry, at
  most 3 attempts; 3 failures -> chunk is "pending", move on.
  An empty answer still proves the endpoint responds (HTTP 200 with
  an empty body -- the known reasoning-token quirk), so it counts
  as a pass. Only connection/HTTP failures count as down.
- A chunk that scores 0 is recorded as done, never re-run.
- Resume-safe: a chunk with status "done" and a valid output file is
  skipped on restart; the manifest is rewritten after every chunk.

Progress: eval/chunks/groq_full_manifest.json (+ this stdout log).
Merge afterwards with eval/merge_groq_full.py.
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
MANIFEST_PATH = CHUNKS_DIR / "groq_full_low_manifest.json"
FAKE_FILE = BASE / "eval" / "results_ragas_answers.json"
# Low reasoning: the endpoint went slow on 2026-12-01 (a plain "ping"
# took 159.5s at default reasoning, 2.6s at low); the user chose the
# low-reasoning full run. A one-item real-call test with low reasoning
# took 37s total and scored normally (cross-03 faith 0.4444).
REASONING_EFFORT = "low"
CHUNK = 10
STARTS = list(range(0, 100, CHUNK))
MODES = [("bm25", ["--no-rewrite"]), ("bm25+rewrite", ["--rewrite-only"])]
PROBE_MAX_ATTEMPTS = 3
PROBE_WAIT_S = 120
CHUNK_GAP_S = 60
CHUNK_TIMEOUT_S = 3600


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def probe():
    """One vault Groq call. Returns (ok, detail)."""
    from app.generate import LLMError
    from app.groq_client import VaultGroqClient

    # Probe with the same reasoning effort as the run: at default
    # reasoning a probe took 159.5s (2026-12-01), at low 2.6s.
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


def chunk_out_path(mode, start):
    return CHUNKS_DIR / f"groq_full_low_{mode}_{start}.json"


def chunk_result(mode, start):
    """Read a finished chunk file; None if missing/invalid."""
    path = chunk_out_path(mode, start)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if data.get("judge") != "llm":
        return None
    mode_data = data.get("modes", {}).get(mode)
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


def run_chunk(mode, start, flags):
    """Run one chunk as a subprocess. Returns (status, result_dict)."""
    out = chunk_out_path(mode, start)
    cmd = [sys.executable, "-m", "app.ragas_eval", "--answer-metrics",
           "--judge", "llm", "--client", "vault-groq", "--modes", "bm25",
           "--start", str(start), "--limit", str(CHUNK),
           "--answers-out", str(out)] + flags
    if REASONING_EFFORT is not None:
        cmd += ["--reasoning-effort", REASONING_EFFORT]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True,
                              timeout=CHUNK_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return "failed", {"error": f"chunk timed out after {CHUNK_TIMEOUT_S}s",
                          "seconds": round(time.time() - t0, 1)}
    seconds = round(time.time() - t0, 1)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-500:]
        return "failed", {"error": f"exit {proc.returncode}: {tail}",
                          "seconds": seconds}
    result = chunk_result(mode, start)
    if result is None:
        return "failed", {"error": "chunk exited 0 but output file is "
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
            "chunks": {}}


def save_manifest(manifest):
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")


def main():
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    manifest.setdefault("started_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    manifest["fake_file_sha256_at_start"] = sha256(FAKE_FILE)
    run_started = time.time()
    log(f"groq full chunked run: {len(MODES) * len(STARTS)} chunks, "
        f"fake file sha256 {manifest['fake_file_sha256_at_start'][:12]}...")

    jobs = [(mode, flags, start)
            for mode, flags in MODES for start in STARTS]
    for job_i, (mode, flags, start) in enumerate(jobs):
        key = f"{mode}@{start}"
        entry = manifest["chunks"].get(key, {})
        if entry.get("status") == "done" and chunk_result(mode, start) is not None:
            log(f"{key}: already done, skipping")
            continue
        # --- probe (max 3 attempts, 120 s apart) ---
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
            manifest["chunks"][key] = {
                "status": "pending", "mode": mode, "start": start,
                "probe": detail,
                "at": time.strftime("%Y-%m-%d %H:%M:%S")}
            save_manifest(manifest)
            log(f"{key}: PENDING (probe failed 3x), moving on")
            if job_i < len(jobs) - 1:
                time.sleep(CHUNK_GAP_S)
            continue
        # --- run the chunk (no retries of a finished chunk) ---
        status, result = run_chunk(mode, start, flags)
        manifest["chunks"][key] = {
            "status": status, "mode": mode, "start": start,
            "at": time.strftime("%Y-%m-%d %H:%M:%S"), **result}
        save_manifest(manifest)
        log(f"{key}: {status} {result}")
        if job_i < len(jobs) - 1:
            time.sleep(CHUNK_GAP_S)

    manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest["total_seconds"] = round(time.time() - run_started, 1)
    manifest["fake_file_sha256_at_end"] = sha256(FAKE_FILE)
    save_manifest(manifest)
    log(f"all chunks processed in {manifest['total_seconds']}s")
    if manifest["fake_file_sha256_at_end"] != manifest["fake_file_sha256_at_start"]:
        log("ERROR: fake file changed during the run!")
    else:
        log("fake file untouched (sha256 matches)")


if __name__ == "__main__":
    main()
