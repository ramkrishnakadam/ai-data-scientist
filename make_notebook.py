"""Build template-style notebooks for the iterations of a finished run.
Usage: python make_notebook.py runs/<project>_<timestamp> [--iteration N]   (default: every iteration)"""
import argparse, sys
from pathlib import Path
import yaml
from iteration_notebook import build
from schemas import RunState


def make(run_dir: Path, iteration: int | None = None, cfg: dict | None = None):
    state = RunState.model_validate_json((run_dir / "run_history.json").read_text())
    cfg = cfg or yaml.safe_load(open(Path(__file__).parent / "config.yaml"))
    out = []
    for i, rec in enumerate(state.history):
        if iteration and rec.iteration != iteration: continue
        path = run_dir / f"iter_{rec.iteration}" / f"iteration_{rec.iteration}_notebook.ipynb"
        errs = build(state, rec, state.history[i - 1] if i else None, run_dir, cfg, path)
        out.append((path, errs))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("--iteration", type=int); a = ap.parse_args()
    for p, errs in make(Path(a.run_dir), a.iteration):
        print(f"Wrote {p}" + (f"  WITH {len(errs)} CELL ERROR(S): {errs}" if errs else "  (all cells ran)"))
