"""Shared helpers: technique tags (the vocabulary shared by Planner, Reviewer and Benchmarker)."""
from __future__ import annotations
import json
from pathlib import Path
from schemas import Plan

# tag -> change-request action that adds the technique to a plan
TAG_ACTIONS = {
    "stratified_split": "use_stratified_split", "kfold_cv": "use_kfold", "class_weights": "add_class_weights",
    "group_split": "use_group_split", "time_split": "use_time_split", "ensemble": "add_ensemble",
    "gradient_boosting": "add_gradient_boosting", "hyperparameter_search": "increase_search",
    "log_transform": "apply_log_transform",
}


def plan_tags(plan: Plan) -> set[str]:
    t = set()
    st = plan.split_strategy.type
    if st in ("stratified", "stratified_kfold"): t.add("stratified_split")
    if st in ("kfold", "stratified_kfold"): t.add("kfold_cv")
    if st == "group": t.add("group_split")
    if st == "time": t.add("time_split")
    if plan.class_weight_balanced: t.add("class_weights")
    names = {m.name for m in plan.models}
    if "voting_ensemble" in names: t.add("ensemble")
    if "gradient_boosting" in names: t.add("gradient_boosting")
    if any(a.transform == "log1p" for a in plan.feature_plan): t.add("log_transform")
    if (plan.search_iterations or 8) >= 8: t.add("hyperparameter_search")
    return t


def context_tags(profile: dict, plan: Plan) -> dict:
    return {"problem_type": plan.problem_type.value,
            "imbalanced": profile.get("minority_fraction", 0.5) < 0.2,
            "has_datetime": bool(profile.get("datetime_columns")),
            "has_entity": bool(profile.get("entity_columns")),
            "small_data": profile.get("n_rows", 0) < 1000}


def lesson_applies(applies_when: dict, ctx: dict) -> bool:
    for k, v in applies_when.items():
        if k == "problem_type":
            if ctx["problem_type"] not in v: return False
        elif ctx.get(k) != v:
            return False
    return True


def load_json(path: Path, default):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


def save_json(path: Path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
