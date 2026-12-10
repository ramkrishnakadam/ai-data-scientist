"""Run training in a subprocess with a timeout; return errors instead of crashing."""
from __future__ import annotations
import json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_job(job_dir: Path, timeout: int) -> tuple[dict, list[str]]:
    try:
        p = subprocess.run([sys.executable, "-m", "tools.train_job", str(job_dir)], cwd=ROOT,
                           capture_output=True, text=True, timeout=timeout,
                           env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    except subprocess.TimeoutExpired:
        return {"results": [], "errors": []}, [f"Training timed out after {timeout}s"]
    (job_dir / "stdout.log").write_text(p.stdout); (job_dir / "stderr.log").write_text(p.stderr)
    rp = job_dir / "result.json"
    if p.returncode != 0 or not rp.exists():
        return {"results": [], "errors": []}, [f"Training subprocess failed (exit {p.returncode}): {p.stderr[-800:]}"]
    return json.loads(rp.read_text()), []
