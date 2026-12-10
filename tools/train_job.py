"""Executed in a sandboxed subprocess by tools/sandbox.py:  python -m tools.train_job <job_dir>
Reads job.json + train.pkl + val.pkl, trains every model in the plan (plus baseline),
writes result.json and fitted pipelines. Never sees the holdout."""
from __future__ import annotations
import itertools, json, sys, time, traceback, warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (make_scorer, f1_score, precision_score, recall_score, confusion_matrix,
                             adjusted_rand_score, brier_score_loss)
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline

from schemas import Plan
from tools.features import build_preprocessor, used_columns
from tools.models import make_estimator, SPACES
from tools.evaluate import compute_metrics, cluster_metrics, higher_is_better
from tools.split import make_cv, make_dev_cv
from tools.evaluate import LOWER_IS_BETTER

warnings.filterwarnings("ignore")


def scorer_for(metric: str, pos_label):
    return {"f1": make_scorer(f1_score, pos_label=pos_label, zero_division=0),
            "precision": make_scorer(precision_score, pos_label=pos_label, zero_division=0),
            "recall": make_scorer(recall_score, pos_label=pos_label, zero_division=0),
            "accuracy": "accuracy", "roc_auc": "roc_auc", "f1_macro": "f1_macro", "r2": "r2",
            "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}.get(metric, "accuracy")


def importances(pipe: Pipeline):
    est = pipe[-1]
    try:
        names = list(pipe[:-1].get_feature_names_out())
    except Exception:
        return {}
    vals = getattr(est, "feature_importances_", None)
    if vals is None and hasattr(est, "coef_"):
        vals = np.abs(np.atleast_2d(est.coef_)).mean(axis=0)
    if vals is None or len(vals) != len(names):
        return {}
    top = sorted(zip(names, map(float, vals)), key=lambda t: -t[1])[:20]
    return dict(top)


SMALL_ROWS = 50_000   # below this, parallelism costs more than it saves


def n_jobs_for(n_rows: int):
    return 1 if n_rows < SMALL_ROWS else -1


def dev_cv_score(plan: Plan, est, dev: pd.DataFrame, clf: bool, pos, k: int, repeats: int):
    """Score a fitted-or-unfitted pipeline by repeated CV on every non-holdout row. Params are held fixed (they were
    tuned on the training rows only), so this is a steadier estimate than one validation split, though slightly optimistic
    for the tuned models because the training rows influenced the parameter choice."""
    cols, tgt = used_columns(plan), plan.target
    if plan.split_strategy.type == "time" and plan.time_column in dev:
        dev = dev.sort_values(plan.time_column, kind="stable")
    X, y = dev[cols], dev[tgt]
    groups = dev[plan.group_column].values if plan.group_column and plan.group_column in dev else None
    cv = make_dev_cv(plan.split_strategy.type, k, repeats, plan.seed, y if clf else None)
    scores = cross_val_score(clone(est), X, y, cv=cv.split(X, y, groups), scoring=scorer_for(plan.primary_metric, pos), n_jobs=1)
    if plan.primary_metric in LOWER_IS_BETTER: scores = -scores
    return float(np.mean(scores)), float(np.std(scores)), int(len(scores))


def run_supervised(plan: Plan, tr: pd.DataFrame, va: pd.DataFrame, out: Path, n_iter: int, folds: int,
                   dev_folds: int = 5, dev_repeats: int = 3):
    cols, tgt = used_columns(plan), plan.target
    Xtr, ytr, Xva, yva = tr[cols], tr[tgt], va[cols], va[tgt]
    clf = plan.problem_type.value in ("binary_classification", "multiclass_classification")
    pos = sorted(ytr.unique())[-1] if clf else None
    groups = tr[plan.group_column].values if plan.group_column and plan.group_column in tr else None
    cv = make_cv(plan.split_strategy.type, folds, plan.seed, ytr if clf else None)
    cv_splits = list(cv.split(Xtr, ytr, groups))
    scoring = scorer_for(plan.primary_metric, pos)
    dev = pd.concat([tr, va]).reset_index(drop=True)
    results, errors = [], []
    for spec_name, space in [("baseline", {})] + [(m.name, m.hyperparameter_space) for m in plan.models]:
        t0 = time.time()
        try:
            est = make_estimator(spec_name, plan.problem_type.value, plan.seed, plan.class_weight_balanced, n_jobs_for(len(dev)))
            pipe = Pipeline([("prep", build_preprocessor(plan, tr)), ("model", est)])
            grid = {f"model__{k}": v for k, v in space.items() if v}
            r = {"name": spec_name}
            if grid:
                size = int(np.prod([len(v) for v in grid.values()]))
                s = RandomizedSearchCV(pipe, grid, n_iter=min(n_iter, size), scoring=scoring, cv=cv_splits,
                                       random_state=plan.seed, n_jobs=1, refit=True, error_score="raise")
                s.fit(Xtr, ytr); best = s.best_estimator_
                r["best_params"] = {k.replace("model__", ""): v for k, v in s.best_params_.items()}
                i = s.best_index_
                r["cv_scores_mean"] = float(s.cv_results_["mean_test_score"][i])
                r["cv_scores_std"] = float(s.cv_results_["std_test_score"][i])
            else:
                best = pipe.fit(Xtr, ytr)
            def ev(X, y):
                pred = best.predict(X)
                proba = best.predict_proba(X) if hasattr(best, "predict_proba") and clf else None
                return compute_metrics(plan.problem_type.value, y, pred, proba), pred, proba
            if spec_name != "baseline":
                try:
                    r["cv_dev_mean"], r["cv_dev_std"], r["cv_dev_n"] = dev_cv_score(plan, best, dev, clf, pos, dev_folds, dev_repeats)
                except Exception as e:  # scoring extra must never sink the model itself
                    r["cv_dev_error"] = f"{type(e).__name__}: {e}"
            r["metrics"], pred, proba = ev(Xva, yva)
            r["train_metrics"], _, _ = ev(Xtr, ytr)
            r["train_time"] = time.time() - t0
            r["feature_importances"] = importances(best)
            diag = {}
            if clf:
                diag["confusion_matrix"] = confusion_matrix(yva, pred).tolist()
                if proba is not None and proba.shape[1] == 2:
                    diag["brier"] = float(brier_score_loss(yva == pos, proba[:, 1]))
            else:
                res = yva.values - pred
                diag.update(residual_mean=float(res.mean()), residual_std=float(res.std()),
                            residual_skew=float(pd.Series(res).skew()))
            r["diagnostics"] = diag
            if spec_name != "baseline" or True:
                p = out / f"{spec_name}.joblib"; joblib.dump(best, p); r["artifact_path"] = str(p)
            results.append(r)
        except Exception as e:
            errors.append(f"{spec_name}: {type(e).__name__}: {e}")
            results.append({"name": spec_name, "error": f"{type(e).__name__}: {e}", "metrics": {}})
            traceback.print_exc()
    refs = reference_baselines(plan, tr, va, dev, clf, pos, dev_folds, dev_repeats)
    return results, errors, refs


def reference_baselines(plan: Plan, tr, va, dev, clf, pos, dev_folds, dev_repeats):
    """Untuned, default-parameter models run through the same preprocessing and the same scoring. They answer
    'does our tuned pipeline beat what anyone gets for free?'. Never selected, never shipped."""
    cols, tgt = used_columns(plan), plan.target
    names = ["logistic_regression", "random_forest", "gradient_boosting"] if clf else ["ridge", "random_forest", "gradient_boosting"]
    out = []
    for nm in ["baseline"] + names:
        try:
            est = make_estimator(nm, plan.problem_type.value, plan.seed, False, n_jobs_for(len(dev)))
            pipe = Pipeline([("prep", build_preprocessor(plan, tr)), ("model", est)]).fit(tr[cols], tr[tgt])
            pred = pipe.predict(va[cols])
            proba = pipe.predict_proba(va[cols]) if clf and hasattr(pipe, "predict_proba") else None
            m = compute_metrics(plan.problem_type.value, va[tgt], pred, proba)
            mean, std, n = dev_cv_score(plan, pipe, dev, clf, pos, dev_folds, dev_repeats)
            out.append({"name": nm, "val_metric": m.get(plan.primary_metric), "cv_dev_mean": mean, "cv_dev_std": std, "cv_dev_n": n})
        except Exception as e:
            out.append({"name": nm, "error": f"{type(e).__name__}: {e}"})
    return out


def run_clustering(plan: Plan, tr: pd.DataFrame, va: pd.DataFrame, out: Path):
    cols = used_columns(plan)
    results, errors = [], []
    for m in plan.models:
        t0 = time.time()
        try:
            prep = build_preprocessor(plan, tr).fit(tr[cols])
            Xtr, Xva = np.asarray(prep.transform(tr[cols])), np.asarray(prep.transform(va[cols]))
            sweep, best = [], None
            if m.name == "dbscan":
                combos = [dict(zip(m.hyperparameter_space, v)) for v in itertools.product(*m.hyperparameter_space.values())]
            else:
                combos = [{"n_clusters": k} for k in m.hyperparameter_space.get("n_clusters", [2, 3, 4, 5, 6])]
            for params in combos:
                est = make_estimator(m.name, "clustering", plan.seed).set_params(**params)
                if hasattr(est, "predict"):
                    est.fit(Xtr); labels = est.predict(Xva)
                else:
                    labels = est.fit_predict(Xva)
                cm = cluster_metrics(Xva, labels)
                row = {"params": params, **cm}
                if m.name == "kmeans": row["inertia"] = float(est.inertia_)
                sweep.append(row)
                if best is None or cm["silhouette"] > best[1]["silhouette"]:
                    best = (est, cm, params, labels)
            est, cm, params, labels = best
            diag = {"sweep": sweep, "predictable": hasattr(est, "predict")}
            if hasattr(est, "predict"):  # stability: ARI across bootstrap refits
                rng = np.random.RandomState(plan.seed); aris, base = [], None
                for _ in range(5):
                    b = clone(est).fit(Xtr[rng.choice(len(Xtr), len(Xtr))]).predict(Xva)
                    if base is not None: aris.append(adjusted_rand_score(base, b))
                    base = b
                diag["stability_ari"] = float(np.mean(aris))
            diag["cluster_sizes"] = {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
            fitted = Pipeline([("prep", prep), ("model", est)])
            p = out / f"{m.name}.joblib"; joblib.dump(fitted, p)
            results.append({"name": m.name, "metrics": cm, "best_params": params, "train_time": time.time() - t0,
                            "artifact_path": str(p), "diagnostics": diag})
        except Exception as e:
            errors.append(f"{m.name}: {type(e).__name__}: {e}")
            results.append({"name": m.name, "error": f"{type(e).__name__}: {e}", "metrics": {}})
    return results, errors


def main(job_dir: str):
    jd = Path(job_dir)
    job = json.loads((jd / "job.json").read_text())
    plan = Plan.model_validate(job["plan"])
    tr, va = pd.read_pickle(jd / "train.pkl"), pd.read_pickle(jd / "val.pkl")
    out = jd / "artifacts"; out.mkdir(exist_ok=True)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1 if len(tr) + len(va) < SMALL_ROWS else None):
        if plan.problem_type.value == "clustering":
            results, errors = run_clustering(plan, tr, va, out); refs = []
        else:
            results, errors, refs = run_supervised(plan, tr, va, out, job["search_iterations"], job["cv_folds"],
                                                   job.get("cv_dev_folds", 5), job.get("cv_dev_repeats", 3))
    (jd / "result.json").write_text(json.dumps({"results": results, "errors": errors, "reference_baselines": refs}, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
