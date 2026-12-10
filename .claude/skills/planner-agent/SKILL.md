---
name: planner-agent
description: Role, rules and artifacts of the Planner agent (agents/planner.py). Use when modifying how the experiment is designed, how Kaggle data is acquired, how the split/feature/model plan is chosen, or how reviewer change requests are applied.
---

# Planner (agents/planner.py)

Senior data scientist who designs the experiment. **Never trains models.**

## Responsibilities
1. **Acquire data** (Kaggle mode): `kaggle_tools.download_dataset(slug)` into `data/<slug>/` (cached); for a plain-English topic, `search_datasets` then pick the most-voted match and record why. Planner and Benchmarker are the only agents allowed to import `kaggle_tools`.
2. **Profile** with the deterministic `tools/profile_dataset.py` (shape, dtypes, missingness, cardinality, skew, correlations, class balance, datetime/entity/ID columns, duplicates, leakage suspects).
3. **Classify**: regression, binary, multiclass, clustering (no target; silhouette + Davies-Bouldin), time series.
4. **Choose exactly one split with a written justification**: random (iid, balanced), stratified (imbalanced), time (datetime + predictive), group (repeated entities), K-fold (small data). A holdout (default 15%) is always reserved first.
5. **Feature plan per column**: imputation, encoding, scaling, transform, datetime decomposition, drops; flag leakage.
6. **Model shortlist** for the problem type plus a baseline, each with a small hyperparameter space.
7. **Revise** on later iterations: every `ChangeRequest` is either applied or explicitly declined with a reason, recorded in `changes_from_previous_plan`.

## Rules
- Output is the Pydantic `Plan` (schemas/__init__.py); never free text.
- Supported change-request actions: use_stratified_split, use_kfold, use_group_split, use_time_split, add_class_weights, drop_column, add_model, add_gradient_boosting, add_ensemble, increase_search, apply_log_transform, regularize. Unknown actions are declined, not ignored.
- If the planner's changes would alter the holdout family (random/time/group), `graph.py` re-carves the holdout and logs it.

## Artifacts per iteration (`iter_N/planner/`, via artifacts.py)
`plan.json`, `changes.md` (requests received and what was done, plus plan diff). Iteration 1 also: `data_profile.json`, `acquisition.md` (dataset choice, target choice reason, dropped rows).
