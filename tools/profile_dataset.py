"""Deterministic dataset profiler."""
from __future__ import annotations
import re
from typing import Optional
import numpy as np
import pandas as pd


def _is_datetime_col(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        sample = s.dropna().astype(str).head(200)
        if len(sample) and sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.9:
            return True
    return False


def profile_dataset(df: pd.DataFrame, target: Optional[str] = None) -> dict:
    n = len(df)
    cols = {}
    dt_cols, id_cols, entity_cols = [], [], []
    for c in df.columns:
        s = df[c]
        info = {"dtype": str(s.dtype), "missing_frac": float(s.isna().mean()), "n_unique": int(s.nunique(dropna=True))}
        if _is_datetime_col(s):
            info["kind"] = "datetime"; dt_cols.append(c)
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            info["kind"] = "numeric"
            info["skew"] = float(s.skew()) if s.notna().sum() > 2 else 0.0
        else:
            info["kind"] = "categorical"
        if info["n_unique"] == n and n > 20 and (info["kind"] == "categorical" or re.search(r"id$|^id", c.lower())):
            id_cols.append(c)
        elif re.search(r"(^|_)(id|customer|user|device|entity)(_|$)", c.lower()) and info["n_unique"] < n * 0.9 and info["n_unique"] > 1 and c != target:
            entity_cols.append(c)
        cols[c] = info
    num = df.select_dtypes("number")
    corr = {}
    if num.shape[1] > 1:
        cm = num.corr().abs()
        corr = {c: {k: round(float(v), 3) for k, v in cm[c].items() if k != c and v > 0.8} for c in cm.columns}
        corr = {k: v for k, v in corr.items() if v}
    prof = {
        "n_rows": n, "n_cols": df.shape[1], "columns": cols,
        "duplicate_rows": int(df.duplicated().sum()),
        "datetime_columns": dt_cols, "id_columns": id_cols, "entity_columns": entity_cols,
        "high_correlations": corr, "target": target,
    }
    if target and target in df.columns:
        t = df[target]
        prof["target_missing"] = int(t.isna().sum())
        if pd.api.types.is_numeric_dtype(t) and t.nunique() > 15:
            prof["target_kind"] = "continuous"
            prof["target_skew"] = float(t.skew())
        else:
            prof["target_kind"] = "discrete"
            vc = t.value_counts(normalize=True)
            prof["class_balance"] = {str(k): round(float(v), 4) for k, v in vc.items()}
            prof["minority_fraction"] = float(vc.min())
            prof["n_classes"] = int(len(vc))
        # leakage suspects: near-perfect single-feature association
        sus = []
        y = t
        for c in df.columns:
            if c == target or cols[c]["kind"] == "datetime":
                continue
            try:
                if cols[c]["kind"] == "numeric" and pd.api.types.is_numeric_dtype(y):
                    r = abs(df[c].corr(y))
                    if r > 0.97: sus.append(f"{c} (|corr with target|={r:.3f})")
                elif cols[c]["kind"] == "categorical" and cols[c]["n_unique"] < n * 0.5:
                    purity = df.groupby(c)[target].agg(lambda v: v.value_counts(normalize=True).iloc[0]).mean() if prof["target_kind"] == "discrete" else 0
                    if purity > 0.995 and cols[c]["n_unique"] > 1: sus.append(f"{c} (category determines target, purity={purity:.3f})")
            except Exception:
                pass
        prof["leakage_suspects"] = sus
    return prof
