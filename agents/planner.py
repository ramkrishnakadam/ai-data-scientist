"""Agent 1: Planner. Designs the experiment; never trains models."""
from __future__ import annotations
import re
from pathlib import Path
import pandas as pd
from agents.common import TAG_ACTIONS, plan_tags
from data_source import LocalFileSource
from llm_client import LLMClient, NullLLM, polish
from schemas import (ChangeRequest, EngineeredFeature, ModelSpec, Plan, ProblemType, SplitStrategy, UserRequest, ColumnAction)
from tools.evaluate import higher_is_better
from tools.features import default_feature_plan
from tools.models import SPACES, default_models, CLASSIFICATION, REGRESSION
from tools.profile_dataset import profile_dataset

TARGET_HINTS = ["target", "label", "class", "churn", "survived", "price", "saleprice", "fraud", "y", "outcome", "default"]
SLUG_RE = re.compile(r"^[\w.-]+/[\w.-]+$")


class Planner:
    def __init__(self, cfg: dict, llm: LLMClient | None = None, kaggle=None):
        self.cfg, self.llm = cfg, llm or NullLLM()
        self.kaggle = kaggle  # injected kaggle_tools module (Planner and Benchmarker only)

    # ---------- data acquisition (Kaggle mode) ----------
    def acquire(self, req: UserRequest) -> tuple[str, UserRequest, list[str]]:
        notes = []
        if req.dataset_path:
            return req.dataset_path, req, notes
        if not req.kaggle_dataset:
            raise ValueError("Provide dataset_path or kaggle_dataset")
        kt = self.kaggle
        if kt is None:
            from tools import kaggle_tools as kt
        slug = req.kaggle_dataset
        if not SLUG_RE.match(slug):
            slug, why = kt.pick_dataset(slug); notes.append(why)
        folder = kt.download_dataset(slug, self.cfg["cache_dir"])
        path = kt.find_data_file(Path(folder))
        notes.append(f"Downloaded {slug} -> {path}")
        return str(path), req.model_copy(update={"benchmark_slug": slug}), notes

    def pick_target(self, df: pd.DataFrame, req: UserRequest) -> tuple[str | None, str]:
        if req.target_column:
            return req.target_column, "user-specified"
        low = {c.lower(): c for c in df.columns}
        for h in TARGET_HINTS:
            if h in low: return low[h], f"column name matches hint '{h}'"
        goal = req.user_goal.lower()
        for lc, c in low.items():
            if lc in goal: return c, "column named in user goal"
        if re.search(r"cluster|segment|group customers|unsupervised", goal):
            return None, "goal implies clustering"
        return df.columns[-1], "fallback: last column"

    # ---------- planning ----------
    def classify(self, profile: dict, target, goal: str) -> ProblemType:
        if target is None: return ProblemType.clustering
        if profile["target_kind"] == "continuous":
            if profile["datetime_columns"] and re.search(r"forecast", goal.lower()): return ProblemType.timeseries
            return ProblemType.regression
        return ProblemType.binary if profile["n_classes"] == 2 else ProblemType.multiclass

    def create_plan(self, req: UserRequest, df: pd.DataFrame, profile: dict, target) -> Plan:
        pt = self.classify(profile, target, req.user_goal)
        clf = pt in (ProblemType.binary, ProblemType.multiclass)
        n = profile["n_rows"]
        minority = profile.get("minority_fraction", 0.5)
        imbalanced = clf and minority < 0.3
        # metric
        default_metric = {"regression": "r2", "time_series_forecasting": "r2", "clustering": "silhouette"}.get(pt.value)
        default_metric = default_metric or ("f1" if pt == ProblemType.binary and imbalanced else "accuracy" if pt == ProblemType.binary else "f1_macro")
        metric = req.metric or default_metric
        secondary = {"binary_classification": ["accuracy", "precision", "recall", "roc_auc"], "multiclass_classification": ["accuracy", "f1_macro"],
                     "regression": ["rmse", "mae"], "time_series_forecasting": ["rmse", "mae"], "clustering": ["davies_bouldin"]}[pt.value]
        secondary = [m for m in secondary if m != metric]
        # split
        group_col = time_col = None
        if pt == ProblemType.clustering:
            st, why = "random", "Unsupervised: random split; stability judged by bootstrap refits."
        elif profile["datetime_columns"]:
            time_col = profile["datetime_columns"][0]
            st, why = "time", f"Datetime column '{time_col}' and a predictive task: train on past, validate on future to avoid look-ahead."
        elif profile["entity_columns"]:
            group_col = profile["entity_columns"][0]
            st, why = "group", f"'{group_col}' repeats across rows; group split keeps an entity entirely in one partition to prevent leakage."
        elif n < 1000:
            st = "stratified_kfold" if clf else "kfold"
            why = f"Only {n} rows: K-fold style validation uses data efficiently."
        elif imbalanced:
            st, why = "stratified", f"Minority class is {minority:.1%}; stratification preserves it in every partition."
        elif clf:
            st, why = "random", "Balanced, i.i.d.-looking data: random split."
        else:
            st, why = "random", "No time or entity structure: random split."
        drop_extra = (group_col,) if group_col else ()
        fp = default_feature_plan(df, profile, target, drop_extra)
        if group_col:
            for a in fp:
                if a.column == group_col: a.reason = "group key (used only for splitting)"
        names = default_models(pt.value)
        plan = Plan(
            iteration=1, problem_type=pt, target=target, primary_metric=metric, secondary_metrics=secondary,
            higher_is_better=higher_is_better(metric),
            split_strategy=SplitStrategy(type=st, parameters={"val_fraction": self.cfg["validation_fraction"], "seed": self.cfg["seed"]}, justification=why),
            holdout_fraction=self.cfg["holdout_fraction"], feature_plan=fp,
            models=[ModelSpec(name=m, hyperparameter_space=SPACES.get(m, {})) for m in names],
            class_weight_balanced=bool(clf and minority < 0.1), group_column=group_col, time_column=time_col,
            leakage_warnings=[f"Suspect leak: {s}" for s in profile.get("leakage_suspects", [])],
            seed=self.cfg["seed"], search_iterations=self.cfg["search_iterations"],
            rationale=f"Problem type {pt.value} for goal '{req.user_goal}'. Primary metric {metric}. {why}")
        plan.rationale = polish(self.llm, plan.rationale, "Rewrite as a short rationale paragraph.")
        return plan

    # ---------- revision ----------
    def revise(self, prev: Plan, change_requests: list[ChangeRequest], profile: dict, df: pd.DataFrame) -> Plan:
        plan = prev.model_copy(deep=True)
        plan.iteration = prev.iteration + 1
        changes = []
        for cr in change_requests:
            res = self._apply(plan, cr, profile, df)
            changes.append(f"[{cr.source}] {cr.action}: {res}")
        plan.changes_from_previous_plan = changes
        return plan

    def _apply(self, plan: Plan, cr: ChangeRequest, profile: dict, df: pd.DataFrame) -> str:
        a, p = cr.action, cr.params
        clf = plan.problem_type in (ProblemType.binary, ProblemType.multiclass)
        names = {m.name for m in plan.models}
        def add_model(name):
            if name in names: return f"declined: {name} already in plan"
            if name not in (CLASSIFICATION if clf else REGRESSION): return f"declined: {name} unsupported for {plan.problem_type.value}"
            plan.models.append(ModelSpec(name=name, hyperparameter_space=SPACES.get(name, {}))); return f"added model {name}"
        if a == "use_stratified_split":
            if not clf: return "declined: stratification only applies to classification"
            if plan.split_strategy.type in ("stratified", "stratified_kfold"): return "declined: already stratified"
            if plan.split_strategy.type in ("time", "group"): return f"declined: {plan.split_strategy.type} split takes precedence over stratification"
            plan.split_strategy.type = "stratified_kfold" if plan.split_strategy.type == "kfold" else "stratified"
            plan.split_strategy.justification += " Switched to stratified on reviewer request."; return "switched to stratified split"
        if a == "use_kfold":
            if plan.split_strategy.type in ("kfold", "stratified_kfold"): return "declined: already K-fold"
            if plan.split_strategy.type in ("time", "group"): return "declined: time/group structure must be respected"
            plan.split_strategy.type = "stratified_kfold" if clf and plan.split_strategy.type == "stratified" else "kfold"
            return f"switched to {plan.split_strategy.type}"
        if a == "use_group_split":
            col = p.get("column") or (profile["entity_columns"][0] if profile["entity_columns"] else None)
            if not col or col not in df.columns: return "declined: no valid group column"
            plan.split_strategy.type, plan.group_column = "group", col
            for fa in plan.feature_plan:
                if fa.column == col: fa.action, fa.reason = "drop", "group key"
            return f"group split on {col}"
        if a == "use_time_split":
            col = p.get("column") or (profile["datetime_columns"][0] if profile["datetime_columns"] else None)
            if not col: return "declined: no datetime column"
            plan.split_strategy.type, plan.time_column = "time", col; return f"time split on {col}"
        if a == "add_class_weights":
            if not clf: return "declined: class weights only apply to classification"
            if plan.class_weight_balanced: return "declined: already enabled"
            plan.class_weight_balanced = True; return "enabled balanced class weights"
        if a == "drop_column":
            col = p.get("column")
            hit = [fa for fa in plan.feature_plan if fa.column == col]
            if not hit: return f"declined: column {col} not in plan"
            hit[0].action, hit[0].reason = "drop", cr.detail; return f"dropped {col}"
        if a == "add_model": return add_model(p.get("name", ""))
        if a == "add_gradient_boosting": return add_model("gradient_boosting")
        if a == "add_ensemble": return add_model("voting_ensemble")
        if a == "increase_search":
            cur = plan.search_iterations or 8
            if cur >= 24: return "declined: search already at cap"
            plan.search_iterations = cur * 2; return f"search iterations {cur} -> {plan.search_iterations}"
        if a == "apply_log_transform":
            n = 0
            for fa in plan.feature_plan:
                info = profile["columns"].get(fa.column, {})
                if fa.action == "use" and info.get("kind") == "numeric" and abs(info.get("skew", 0)) > 1 and fa.transform != "log1p" and df[fa.column].min() >= 0:
                    fa.transform = "log1p"; n += 1
            return f"log1p applied to {n} skewed non-negative columns" if n else "declined: no eligible skewed columns"
        if a == "engineer_features":
            return self._engineer(plan, profile, df)
        if a == "regularize":
            for m in plan.models:
                if m.name in ("decision_tree", "random_forest"): m.hyperparameter_space.update(max_depth=[3, 5, 8], min_samples_leaf=[5, 20])
                if m.name == "gradient_boosting": m.hyperparameter_space.update(max_depth=[3, 4], learning_rate=[0.03, 0.1], max_iter=[100, 200])
                if m.name == "neural_network": m.hyperparameter_space.update(alpha=[1e-2, 1e-1])
            return "restricted hyperparameter spaces to stronger regularization"
        return f"declined: unsupported action '{a}' (reason: Planner has no handler)"

    # ---------- feature engineering ----------
    def _engineer(self, plan: Plan, profile: dict, df: pd.DataFrame) -> str:
        """Propose stateless, row-wise derived columns from what the data itself shows. Generic rules, no dataset names."""
        from schemas import ColumnAction
        if plan.engineered_features: return "declined: features were already engineered in an earlier iteration"
        n = len(df); taken = {a.column for a in plan.feature_plan} | {plan.target}
        cols = [c for c in df.columns if c != plan.target and c not in (plan.group_column, plan.time_column)]
        specs: list[EngineeredFeature] = []
        def new(name):
            base, k = name, 2
            while name in taken: name = f"{base}_{k}"; k += 1
            taken.add(name); return name
        titled = set()
        for c in cols:   # honorific-like token inside free text
            if df[c].dtype != object and not pd.api.types.is_string_dtype(df[c]): continue
            if df[c].nunique() < 0.5 * n: continue
            hit = df[c].astype(str).str.contains(r"\b[A-Z][a-z]{1,12}\.", regex=True).mean()
            if hit >= 0.5:
                specs.append(EngineeredFeature(name=new(f"{c}_title"), kind="title", sources=[c], reason=f"{hit:.0%} of '{c}' values contain a title-like token; the token often separates groups that the raw text cannot")); titled.add(c)
        for c in cols:   # code-like strings: first letter
            if c in titled or (df[c].dtype != object and not pd.api.types.is_string_dtype(df[c])): continue
            v = df[c].dropna().astype(str)
            if len(v) < 20 or v.nunique() < 10: continue
            has_digit, starts_alpha = v.str.contains(r"\d").mean(), v.str.match(r"^\s*[A-Za-z]").mean()
            if has_digit >= 0.5 and starts_alpha >= 0.5:
                specs.append(EngineeredFeature(name=new(f"{c}_prefix"), kind="prefix", sources=[c], reason=f"'{c}' looks like a code ({starts_alpha:.0%} start with a letter); the letter groups similar items"))
        for c in cols:   # was it recorded at all?
            mf = float(df[c].isna().mean())
            if 0.05 <= mf < 1.0:
                specs.append(EngineeredFeature(name=new(f"{c}_missing"), kind="missing_flag", sources=[c], reason=f"{mf:.0%} of '{c}' is missing; whether it was recorded can itself be informative"))
        counts = [c for c in cols if pd.api.types.is_integer_dtype(df[c]) and 4 <= df[c].nunique() <= 12 and df[c].min() >= 0 and (df[c] == 0).mean() >= 0.5]
        if len(counts) >= 2:
            specs.append(EngineeredFeature(name=new("_".join(counts[:3]) + "_total"), kind="count_total", sources=counts[:3], reason=f"{', '.join(counts[:3])} are zero-inflated counts; their total is a single size measure"))
        if not specs: return "declined: no eligible text, code, missing-heavy or count columns found"
        for e in specs[:8]:
            plan.engineered_features.append(e)
            num = e.kind in ("missing_flag", "count_total")
            plan.feature_plan.append(ColumnAction(column=e.name, action="use", imputation="median" if num else "most_frequent",
                                                  encoding=None if num else "onehot", scaling="none" if e.kind == "missing_flag" else ("standard" if num else None),
                                                  reason=f"engineered: {e.reason}"))
        return "added derived features " + ", ".join(e.name for e in plan.engineered_features)
