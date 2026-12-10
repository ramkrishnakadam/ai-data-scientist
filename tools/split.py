"""Splitting. The holdout is carved out first (carve_holdout); the Worker only ever receives
the remaining 'dev' frame, which it splits into train/validation (split_dev)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import (train_test_split, GroupShuffleSplit, StratifiedKFold, KFold,
                                     GroupKFold, TimeSeriesSplit, RepeatedStratifiedKFold, RepeatedKFold)


def _stratifiable(y) -> bool:
    return y is not None and y.nunique() > 1 and y.value_counts().min() >= 3


def holdout_kind(strategy: str) -> str:
    return strategy if strategy in ("time", "group") else "random"


def _two_way(df: pd.DataFrame, strategy: str, target, frac: float, seed: int, group_col, time_col):
    """Split positional indices into (first, last) with `last` ~ frac of rows."""
    n = len(df); idx = np.arange(n)
    y = df[target] if target and target in df.columns else None
    if strategy == "time":
        order = np.argsort(pd.to_datetime(df[time_col]).values, kind="stable")
        k = int(round(n * frac))
        return order[: n - k], order[n - k:]
    if strategy == "group":
        g = df[group_col].values
        a, b = next(GroupShuffleSplit(1, test_size=frac, random_state=seed).split(idx, groups=g))
        return a, b
    strat = strategy in ("stratified", "stratified_kfold") and _stratifiable(y)
    a, b = train_test_split(idx, test_size=frac, random_state=seed, stratify=y.values if strat else None)
    return np.sort(a), np.sort(b)


def carve_holdout(df, strategy, target, holdout_frac, seed, group_col=None, time_col=None):
    """Return (dev_idx, holdout_idx)."""
    return _two_way(df, strategy, target, holdout_frac, seed, group_col, time_col)


def split_dev(dev: pd.DataFrame, strategy, target, val_frac, seed, group_col=None, time_col=None):
    """Return (train_idx, val_idx) positional within `dev`. val_frac is a fraction of dev."""
    if strategy in ("kfold", "stratified_kfold"):
        y = dev[target] if target and target in dev.columns else None
        strat = strategy == "stratified_kfold" and _stratifiable(y)
        sp = (StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(dev)), y.values)
              if strat else KFold(5, shuffle=True, random_state=seed).split(np.zeros(len(dev))))
        return next(iter(sp))
    return _two_way(dev, strategy, target, val_frac, seed, group_col, time_col)


def make_cv(strategy: str, k: int, seed: int, y=None):
    """CV splitter for hyperparameter search on the training set."""
    if strategy == "time":
        return TimeSeriesSplit(k)
    if strategy == "group":
        return GroupKFold(k)
    if strategy in ("stratified", "stratified_kfold") and y is not None and _stratifiable(pd.Series(y)):
        return StratifiedKFold(k, shuffle=True, random_state=seed)
    return KFold(k, shuffle=True, random_state=seed)


def make_dev_cv(strategy: str, k: int, repeats: int, seed: int, y=None):
    """Repeated CV over ALL development rows (train + validation; never the holdout) used to score models.
    Time and group splits cannot be repeated without leaking, so they run a single pass."""
    if strategy == "time":
        return TimeSeriesSplit(k)
    if strategy == "group":
        return GroupKFold(k)
    if strategy in ("stratified", "stratified_kfold") and y is not None and _stratifiable(pd.Series(y)):
        return RepeatedStratifiedKFold(n_splits=k, n_repeats=repeats, random_state=seed)
    return RepeatedKFold(n_splits=k, n_repeats=repeats, random_state=seed)
