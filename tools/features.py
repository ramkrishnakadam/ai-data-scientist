"""Preprocessing built from the Planner's per-column feature plan. Always used inside a Pipeline,
so it is fit on training data only."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, FunctionTransformer


class DatetimeDecomposer(BaseEstimator, TransformerMixin):
    def __init__(self, columns=None):
        self.columns = columns
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        for c in self.columns or []:
            d = pd.to_datetime(X[c], errors="coerce")
            X[f"{c}__year"] = d.dt.year; X[f"{c}__month"] = d.dt.month
            X[f"{c}__dow"] = d.dt.dayofweek; X[f"{c}__day"] = d.dt.day
            X = X.drop(columns=[c])
        return X


def apply_engineering(df: pd.DataFrame, specs: list[dict]) -> pd.DataFrame:
    """Add the Planner's derived columns. Every rule is row-wise and stateless, so it can run before any split."""
    out = df.copy()
    def clean(s):
        s = s.astype(object)
        return s.where(s.notna(), np.nan)
    for sp in specs:
        name, kind, src = sp["name"], sp["kind"], sp["sources"]
        if kind == "missing_flag":      # was the value recorded at all?
            out[name] = df[src[0]].isna().astype(int)
        elif kind == "title":           # honorific / role token inside free text, e.g. "Mr", "Dr"
            out[name] = clean(df[src[0]].astype(str).str.extract(r"\b([A-Z][a-z]{1,12})\.")[0])
        elif kind == "prefix":          # leading letter of a code such as 'C85' or 'A/5 21171'
            out[name] = clean(df[src[0]].astype(str).str.extract(r"^\s*([A-Za-z])")[0].str.upper())
        elif kind == "count_total":     # total across related zero-inflated count columns
            out[name] = df[src].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
    return out


class RowFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, specs=None):
        self.specs = specs
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return apply_engineering(X, self.specs or [])


def _log1p(x):
    return np.log1p(np.clip(x, 0, None))


def used_columns(plan) -> list[str]:
    """Raw columns the pipeline must be given: modelled columns plus the sources of derived ones."""
    eng = {e.name for e in plan.engineered_features}
    cols = [a.column for a in plan.feature_plan if a.action == "use" and a.column not in eng]
    for e in plan.engineered_features:
        for c in e.sources:
            if c not in cols: cols.append(c)
    return cols


def build_preprocessor(plan, df: pd.DataFrame) -> Pipeline:
    num, cat_oh, cat_ord, dt = [], [], [], []
    log_cols, noscale = set(), set()
    present = set(df.columns) | {e.name for e in plan.engineered_features}
    for a in plan.feature_plan:
        if a.action != "use" or a.column not in present:
            continue
        if a.datetime_decompose:
            dt.append(a.column); continue
        if a.encoding in ("onehot", "ordinal", "target"):
            (cat_oh if a.encoding == "onehot" else cat_ord).append(a.column)  # target enc -> ordinal fallback (leakage-safe)
        else:
            num.append(a.column)
            if a.transform == "log1p": log_cols.add(a.column)
            if a.scaling == "none": noscale.add(a.column)
    dt_cols = [f"{c}__{p}" for c in dt for p in ("year", "month", "dow", "day")]
    num_all = num + dt_cols
    def numeric_pipe(cols):
        steps = [("imp", SimpleImputer(strategy="median"))]
        return Pipeline(steps)
    transformers = []
    plain = [c for c in num_all if c not in log_cols]
    scaled = [c for c in plain if c not in noscale]
    unscaled = [c for c in plain if c in noscale]
    if scaled: transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), scaled))
    if unscaled: transformers.append(("num_ns", SimpleImputer(strategy="median"), unscaled))
    if log_cols:
        transformers.append(("num_log", Pipeline([("imp", SimpleImputer(strategy="median")), ("log", FunctionTransformer(_log1p)), ("sc", StandardScaler())]), sorted(log_cols)))
    if cat_oh:
        transformers.append(("cat_oh", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False))]), cat_oh))
    if cat_ord:
        transformers.append(("cat_ord", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), cat_ord))
    ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    steps = [("dt", DatetimeDecomposer(dt)), ("prep", ct)]
    if plan.engineered_features:
        steps.insert(0, ("fe", RowFeatureEngineer([e.model_dump() for e in plan.engineered_features])))
    return Pipeline(steps)


def default_feature_plan(df: pd.DataFrame, profile: dict, target, drop_extra=()):
    """Build a per-column plan from the profile."""
    from schemas import ColumnAction
    plan = []
    n = profile["n_rows"]
    leak = {s.split(" ")[0] for s in profile.get("leakage_suspects", [])}
    for c, info in profile["columns"].items():
        if c == target: continue
        if c in profile["id_columns"] or c in drop_extra:
            plan.append(ColumnAction(column=c, action="drop", reason="identifier / requested drop")); continue
        if c in leak:
            plan.append(ColumnAction(column=c, action="drop", reason="leakage suspect")); continue
        if info["n_unique"] <= 1:
            plan.append(ColumnAction(column=c, action="drop", reason="constant")); continue
        if info["missing_frac"] > 0.6:
            plan.append(ColumnAction(column=c, action="drop", reason=f"{info['missing_frac']:.0%} missing")); continue
        if info["kind"] == "datetime":
            plan.append(ColumnAction(column=c, datetime_decompose=True, imputation="median", reason="datetime decomposition")); continue
        if info["kind"] == "categorical":
            enc = "onehot" if info["n_unique"] <= 30 else "ordinal"
            plan.append(ColumnAction(column=c, imputation="most_frequent", encoding=enc, reason=f"{info['n_unique']} levels")); continue
        skew = abs(info.get("skew", 0))
        nonneg = bool(df[c].min() >= 0) if df[c].notna().any() else False
        plan.append(ColumnAction(column=c, imputation="median", scaling="standard",
                                 transform="log1p" if skew > 2 and nonneg else None,
                                 reason=f"skew={info.get('skew', 0):.2f}"))
    return plan
