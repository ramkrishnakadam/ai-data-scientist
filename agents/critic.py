"""LLM critic: an optional, advisory second opinion on each iteration.

Runs after the rule-based pre-review and before the Benchmarker. It reads summaries only
(profile, plan, Worker metrics, rule findings), never raw rows or the holdout.

Guardrails are enforced here in code, not by the prompt:
- it cannot approve: it never sees or sets the verdict, and final_review is unchanged;
- it cannot block: every concern is capped at severity `warning` (only `critical` blocks);
- it cannot invent actions: suggested actions must be ones the Planner handles;
- it can cancel only rule-based (`source="reviewer"`) requests that are not safety fixes,
  never lesson or benchmarker requests, never while a critical finding is open, and never
  in a way that leaves a missed goal with nothing to try.
Without an LLM (no ANTHROPIC_API_KEY) or with `llm_critic: false`, the pipeline is unchanged.
"""
from __future__ import annotations
import json
from llm_client import LLMClient, NullLLM
from schemas import (CancelRequest, ChangeRequest, Critique, CritiqueRecord, Finding, Plan,
                     ReviewerOutput, Severity, UserRequest, WorkerOutput)

# Change-request actions the Planner implements (agents/planner.py: Planner._apply).
PLANNER_ACTIONS = {
    "use_stratified_split", "use_kfold", "use_group_split", "use_time_split", "add_class_weights",
    "drop_column", "add_model", "add_gradient_boosting", "add_ensemble", "increase_search",
    "apply_log_transform", "engineer_features", "regularize",
}
# What each action does in the Planner, so suggestions match real behaviour.
ACTION_HELP = {
    "use_stratified_split": "switch a plain random/kfold split to stratified (no-op if already stratified)",
    "use_kfold": "switch a single split to K-fold (no-op if already K-fold)",
    "use_group_split": "group split on params.column (an entity id column)",
    "use_time_split": "time-ordered split on params.column (a datetime column)",
    "add_class_weights": "balanced class weights for classifiers",
    "drop_column": "drop params.column from the features",
    "add_model": "add params.name, one of: logistic_regression, decision_tree, random_forest, gradient_boosting, neural_network, voting_ensemble (regression: linear_regression, ridge, ...)",
    "add_gradient_boosting": "add gradient_boosting", "add_ensemble": "add a soft-voting ensemble of the plan's models",
    "increase_search": "double the random-search draws per model (cap 24)",
    "apply_log_transform": "log1p every non-negative numeric feature with |skew| > 1",
    "engineer_features": "derive generic row-wise features (text tokens, code prefixes, missing flags, counts)",
    "regularize": "narrow tree/boosting/neural-net search spaces to shallower, more regularized settings (does NOT change logistic regression)",
}
# Rule requests that fix leakage or split validity: the critic may never cancel these.
PROTECTED_ACTIONS = {"drop_column", "use_time_split", "use_group_split", "use_stratified_split"}

SYSTEM = """You are a senior data scientist giving a second opinion on one iteration of an automated ML pipeline.
Rule-based checks have already run. Your job: catch what generic rules miss given THIS dataset and goal.
- Point out real risks (domain fit of the metric, redundant features, small-sample uncertainty, suspicious results).
- Suggest changes only from allowed_actions, and only when that action's described effect is what you want
  (if no action does what you want, say it in domain_notes instead). Never suggest a no-op.
- If a rule-based change request clearly does not fit this data, list it under "cancel" with a reason.
- Be concrete and brief. Do not restate findings the rules already made. Do not invent numbers.
Return ONLY a JSON object:
{"concerns": [{"check": "<short_snake_case>", "severity": "info|warning", "evidence": "<one or two sentences>"}],
 "suggested_changes": [{"action": "<allowed action>", "detail": "<why, specific>", "params": {}}],
 "cancel": [{"action": "<action of an existing change request>", "reason": "<why it does not fit>"}],
 "domain_notes": "<2-4 sentences of advice for a human reading the report>"}"""


def _r(x, n=4):
    return round(x, n) if isinstance(x, float) else x


def _feature_summary(plan: Plan) -> dict:
    """Every column's treatment, grouped so the model sees the whole plan (all used columns, not just exceptions)."""
    used = [a for a in plan.feature_plan if a.action == "use"]
    group = lambda attr: {v: [a.column for a in used if getattr(a, attr) == v] for v in {getattr(a, attr) for a in used} if v}
    return {"n_used": len(used), "used_columns": [a.column for a in used],
            "dropped": {a.column: a.reason for a in plan.feature_plan if a.action != "use"},
            "imputation": group("imputation"), "scaling": group("scaling"), "encoding": group("encoding"), "transform": group("transform"),
            "note": "Preprocessing is a scikit-learn Pipeline fitted inside each training fold."}


def build_context(req: UserRequest, plan: Plan, w: WorkerOutput, pre: ReviewerOutput, profile: dict) -> dict:
    cols = {}
    for c, info in list(profile.get("columns", {}).items())[:60]:
        cols[c] = {k: _r(info[k], 3) for k in ("kind", "dtype", "missing_frac", "n_unique", "skew") if k in info}
    return {
        "goal": req.user_goal, "target": plan.target, "problem_type": plan.problem_type.value,
        "primary_metric": plan.primary_metric, "threshold": req.threshold, "iteration": plan.iteration,
        "data": {"n_rows": profile.get("n_rows"), "n_cols": profile.get("n_cols"), "class_balance": profile.get("class_balance"),
                 "columns": cols, "high_correlations_over_0.8": profile.get("high_correlations", {}),
                 "id_columns": profile.get("id_columns"), "entity_columns": profile.get("entity_columns"),
                 "datetime_columns": profile.get("datetime_columns"), "leakage_suspects": profile.get("leakage_suspects")},
        "plan": {"split": plan.split_strategy.type, "holdout_fraction": plan.holdout_fraction,
                 "class_weight_balanced": plan.class_weight_balanced, "models": [m.name for m in plan.models],
                 "features": _feature_summary(plan),
                 "engineered_features": [e.name for e in plan.engineered_features]},
        "evaluation": {"train_rows": w.split_summary.get("train_rows"), "validation_rows": w.split_summary.get("val_rows"),
                       "holdout_rows": max((profile.get("n_rows") or 0) - (w.split_summary.get("train_rows") or 0) - (w.split_summary.get("val_rows") or 0), 0) or None,
                       "note": "All metrics below are from training and the validation split (single split) or cross-validation over non-holdout rows. "
                               "The holdout is sealed and its results are NOT shown to you; never describe these numbers as holdout results."},
        "results": [{"model": r.name, "val": _r(r.metrics.get(plan.primary_metric)), "train": _r(r.train_metrics.get(plan.primary_metric)),
                     "cv_mean": _r(r.cv_dev_mean if r.cv_dev_mean is not None else r.cv_scores_mean),
                     "cv_std": _r(r.cv_dev_std if r.cv_dev_std is not None else r.cv_scores_std),
                     "other_val_metrics": {k: _r(v) for k, v in r.metrics.items() if k != plan.primary_metric},
                     "best_params": r.best_params, "error": r.error} for r in w.results],
        "untuned_defaults": [{"model": b.get("name"), "cv_mean": _r(b.get("cv_dev_mean"))} for b in w.reference_baselines],
        "rule_findings": [{"check": f.check, "severity": f.severity.value, "evidence": f.evidence} for f in pre.findings],
        "rule_change_requests": [{"action": c.action, "source": c.source, "detail": c.detail} for c in pre.change_requests],
        "allowed_actions": ACTION_HELP,
    }


class Critic:
    def __init__(self, cfg: dict, llm: LLMClient | None = None):
        self.cfg, self.llm = cfg, llm or NullLLM()

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("llm_critic", True)) and self.llm.available

    def run(self, req: UserRequest, plan: Plan, w: WorkerOutput, pre: ReviewerOutput, profile: dict) -> CritiqueRecord:
        rec = CritiqueRecord(iteration=plan.iteration, model=getattr(self.llm, "model", ""))
        if not self.enabled:
            rec.status = "skipped"; return rec
        prompt = "Iteration summary (JSON):\n" + json.dumps(build_context(req, plan, w, pre, profile), default=str, indent=1)
        rec.prompt = prompt
        crit, err = None, ""
        for _ in range(3):   # one call plus up to two repairs on invalid JSON
            try:
                raw = self.llm.complete(SYSTEM, prompt + (f"\n\nYour previous output was invalid: {err}\nReturn valid JSON only." if err else ""))
            except Exception as e:   # network/API errors never stop the run
                rec.status, rec.error = "error", f"{type(e).__name__}: {e}"; return rec
            rec.raw_response = raw
            try:
                crit = Critique.model_validate(json.loads(raw[raw.index("{"): raw.rindex("}") + 1])); break
            except Exception as e:
                err = str(e)[:500]
        if crit is None:
            rec.status, rec.error = "error", f"invalid critique after retries: {err}"; return rec
        return self._guard(crit, rec, pre)

    def _guard(self, crit: Critique, rec: CritiqueRecord, pre: ReviewerOutput) -> CritiqueRecord:
        for f in crit.concerns:
            if f.severity == Severity.critical:
                rec.rejected.append(f"severity of '{f.check}' capped critical -> warning")
                f = f.model_copy(update={"severity": Severity.warning})
            rec.concerns.append(f.model_copy(update={"check": f"llm_critic:{f.check}"}))
        existing = {c.action for c in pre.change_requests}
        for c in crit.suggested_changes:
            if c.action not in PLANNER_ACTIONS:
                rec.rejected.append(f"suggestion '{c.action}' dropped: not an action the Planner supports")
            elif c.action in existing:
                rec.rejected.append(f"suggestion '{c.action}' dropped: already requested by the rules")
            else:
                rec.suggested_changes.append(c.model_copy(update={"source": "llm_critic"})); existing.add(c.action)
        has_critical = any(f.severity == Severity.critical for f in pre.findings)
        remaining = list(pre.change_requests)
        for k in crit.cancel:
            target = next((c for c in remaining if c.action == k.action), None)
            why = ("no such change request" if target is None else
                   f"source is '{target.source}', only rule requests can be cancelled" if target.source != "reviewer" else
                   "it fixes leakage or split validity" if k.action in PROTECTED_ACTIONS else
                   "a critical finding is open" if has_critical else
                   "the goal is missed and nothing else would be left to try"
                   if not pre.meets_criteria and len(remaining) + len(rec.suggested_changes) <= 1 else "")
            if why:
                rec.rejected.append(f"cancel '{k.action}' refused: {why}")
            else:
                remaining.remove(target); rec.cancelled.append(k)
        rec.domain_notes = crit.domain_notes
        return rec


def apply_critique(pre: ReviewerOutput, rec: CritiqueRecord) -> ReviewerOutput:
    """Fold an accepted critique into the pre-review. Severities are already capped, so this never adds a blocker."""
    if rec.status != "ok":
        return pre
    out = pre.model_copy(deep=True)
    out.findings += [f for f in rec.concerns if f.severity != Severity.critical]
    gone = {k.action for k in rec.cancelled}
    out.findings += [Finding(check="llm_critic:cancelled", severity=Severity.info, evidence=f"Cancelled rule request '{k.action}': {k.reason}") for k in rec.cancelled]
    out.change_requests = [c for c in out.change_requests if not (c.source == "reviewer" and c.action in gone)] + rec.suggested_changes
    return out
