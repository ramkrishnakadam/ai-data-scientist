"""Agent 2: Worker. Executes the plan exactly; no strategy decisions; no holdout access; no Kaggle access."""
from __future__ import annotations
import json, shutil
from pathlib import Path
import pandas as pd
from schemas import ModelResult, Plan, WorkerOutput
from tools.sandbox import run_job
from tools.split import split_dev


class Worker:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def run(self, plan: Plan, dev: pd.DataFrame, run_dir: Path) -> WorkerOutput:
        it_dir = Path(run_dir) / f"iter_{plan.iteration}" / "worker"; it_dir.mkdir(parents=True, exist_ok=True)
        warnings, dropped = [], []
        dev = dev.reset_index(drop=True)
        if plan.target:
            bad = int(dev[plan.target].isna().sum())
            if bad:
                dev = dev[dev[plan.target].notna()].reset_index(drop=True)
                dropped.append(f"Dropped {bad} rows with missing target '{plan.target}'")
        if plan.split_strategy.type == "time":
            bad = int(pd.to_datetime(dev[plan.time_column], errors="coerce").isna().sum())
            if bad:
                dev = dev[pd.to_datetime(dev[plan.time_column], errors="coerce").notna()].reset_index(drop=True)
                dropped.append(f"Dropped {bad} rows with unparseable time column '{plan.time_column}'")
        vf = plan.split_strategy.parameters.get("val_fraction", self.cfg["validation_fraction"]) / (1 - plan.holdout_fraction)
        tr_i, va_i = split_dev(dev, plan.split_strategy.type, plan.target, vf, plan.seed, plan.group_column, plan.time_column)
        tr, va = dev.iloc[tr_i], dev.iloc[va_i]
        summary = {"train_rows": len(tr), "val_rows": len(va), "seed": plan.seed, "strategy": plan.split_strategy.type}
        if plan.target and plan.problem_type.value.endswith("classification"):
            summary["class_balance"] = {"train": tr[plan.target].value_counts(normalize=True).round(4).astype(float).to_dict(),
                                        "val": va[plan.target].value_counts(normalize=True).round(4).astype(float).to_dict()}
            summary["class_balance"] = json.loads(json.dumps(summary["class_balance"], default=str))
        if plan.group_column:
            summary["group_overlap"] = len(set(tr[plan.group_column]) & set(va[plan.group_column]))
        tr.to_pickle(it_dir / "train.pkl"); va.to_pickle(it_dir / "val.pkl")
        (it_dir / "job.json").write_text(json.dumps({"plan": json.loads(plan.model_dump_json()),
                                                      "search_iterations": plan.search_iterations or self.cfg["search_iterations"],
                                                      "cv_folds": self.cfg["cv_folds"],
                                                      "cv_dev_folds": self.cfg.get("cv_dev_folds", 5), "cv_dev_repeats": self.cfg.get("cv_dev_repeats", 3)}))
        code_dir = it_dir / "code"; code_dir.mkdir(exist_ok=True)
        for f in ("train_job.py", "features.py", "models.py", "evaluate.py", "split.py"):
            shutil.copy(Path(__file__).resolve().parent.parent / "tools" / f, code_dir / f)
        raw, errs = run_job(it_dir, self.cfg["worker_timeout_seconds"])
        results = [ModelResult(**{k: v for k, v in r.items() if k in ModelResult.model_fields}) for r in raw["results"]]
        errs += raw.get("errors", [])
        base = next((r.metrics for r in results if r.name == "baseline"), {})
        # pickles hold row-level data; remove after use to keep run dirs small and avoid stale holdout-adjacent copies
        for f in ("train.pkl", "val.pkl"): (it_dir / f).unlink(missing_ok=True)
        if not any(r.error is None and r.name != "baseline" for r in results):
            warnings.append("No non-baseline model trained successfully")
        return WorkerOutput(iteration=plan.iteration, split_summary=summary, results=[r for r in results if r.name != "baseline" or True],
                            baseline_metrics=base, reference_baselines=raw.get("reference_baselines", []), errors=errs, warnings=warnings, dropped_rows=dropped, code_path=str(code_dir))
