"""Metrics and the holdout vault. Only the Reviewer touches the vault."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn import metrics as M

LOWER_IS_BETTER = {"rmse", "mae", "davies_bouldin", "mse"}


def higher_is_better(metric: str) -> bool:
    return metric not in LOWER_IS_BETTER


def compute_metrics(problem_type: str, y_true, y_pred, y_proba=None) -> dict[str, float]:
    if problem_type in ("binary_classification", "multiclass_classification"):
        out = {"accuracy": M.accuracy_score(y_true, y_pred)}
        if problem_type == "binary_classification":
            labels = sorted(pd.unique(y_true))
            pos = labels[-1]
            out.update(f1=M.f1_score(y_true, y_pred, pos_label=pos, zero_division=0),
                       precision=M.precision_score(y_true, y_pred, pos_label=pos, zero_division=0),
                       recall=M.recall_score(y_true, y_pred, pos_label=pos, zero_division=0))
            if y_proba is not None and len(labels) == 2:
                out["roc_auc"] = M.roc_auc_score(y_true, y_proba[:, 1])
        out["f1_macro"] = M.f1_score(y_true, y_pred, average="macro", zero_division=0)
        if problem_type == "multiclass_classification":
            out["f1"] = out["f1_macro"]
        return {k: float(v) for k, v in out.items()}
    mse = M.mean_squared_error(y_true, y_pred)
    return {"r2": float(M.r2_score(y_true, y_pred)), "rmse": float(np.sqrt(mse)),
            "mae": float(M.mean_absolute_error(y_true, y_pred)), "mse": float(mse)}


def cluster_metrics(X, labels) -> dict[str, float]:
    mask = labels != -1
    if len(set(labels[mask])) < 2 or mask.sum() < 3:
        return {"silhouette": -1.0, "davies_bouldin": 99.0, "n_clusters": float(len(set(labels[mask])))}
    return {"silhouette": float(M.silhouette_score(X[mask], labels[mask])),
            "davies_bouldin": float(M.davies_bouldin_score(X[mask], labels[mask])),
            "n_clusters": float(len(set(labels[mask])))}


def meets(metric: str, value: float, threshold: float) -> bool:
    return value >= threshold if higher_is_better(metric) else value <= threshold


class HoldoutVault:
    """Holds the holdout rows. The Worker is never given a reference to this object.
    Each `evaluate` call is logged; at most one call is allowed per iteration."""
    def __init__(self, df_holdout: pd.DataFrame, target, plan_problem_type: str, log_path: Path):
        self._df, self._target, self._pt = df_holdout, target, plan_problem_type
        self.log_path = Path(log_path); self.calls: dict[int, int] = {}

    def evaluate(self, model_path: str, iteration: int) -> dict[str, float]:
        if self.calls.get(iteration, 0) >= 1:
            raise RuntimeError(f"Holdout already evaluated for iteration {iteration}")
        self.calls[iteration] = 1
        pipe = joblib.load(model_path)
        if self._pt == "clustering":
            X = pipe[:-1].transform(self._df)
            res = cluster_metrics(np.asarray(X), pipe[-1].predict(X))
        else:
            X, y = self._df.drop(columns=[self._target]), self._df[self._target]
            pred = pipe.predict(X)
            proba = pipe.predict_proba(X) if hasattr(pipe, "predict_proba") else None
            res = compute_metrics(self._pt, y, pred, proba)
            extra = {}
            if self._pt.endswith("classification"):
                labels = sorted(pd.unique(y))
                extra = {"labels": [str(l) for l in labels], "confusion_matrix": M.confusion_matrix(y, pred, labels=labels).tolist()}
        with open(self.log_path, "a") as f:
            f.write(json.dumps({"iteration": iteration, "model_path": model_path, "metrics": res, "n_rows": int(len(self._df)), **(extra if self._pt != "clustering" else {})}) + "\n")
        return res
