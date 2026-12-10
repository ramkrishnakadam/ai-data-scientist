"""Tracker interface. Local JSONL file store; MLflow adapter used if installed."""
from __future__ import annotations
import json, time
from pathlib import Path


class Tracker:
    def __init__(self, run_dir: str):
        self.path = Path(run_dir) / "tracking.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._mlflow = None
        try:
            import mlflow  # optional
            mlflow.set_tracking_uri(f"file:{Path(run_dir).resolve()}/mlruns")
            self._mlflow = mlflow
        except Exception:
            pass

    def log(self, kind: str, **data):
        with open(self.path, "a") as f:
            f.write(json.dumps({"t": time.time(), "kind": kind, **data}, default=str) + "\n")
        if self._mlflow and kind == "metrics":
            try:
                with self._mlflow.start_run(run_name=data.get("name", "run"), nested=True):
                    self._mlflow.log_metrics({k: v for k, v in data.get("metrics", {}).items() if isinstance(v, (int, float))})
            except Exception:
                pass
