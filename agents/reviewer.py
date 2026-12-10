"""Agent 3: Reviewer. Skeptical, independent. The only agent allowed to evaluate the holdout."""
from __future__ import annotations
import math
from pathlib import Path
from agents.common import TAG_ACTIONS, context_tags, lesson_applies, load_json, plan_tags
from llm_client import LLMClient, NullLLM, polish
from schemas import (BenchmarkReport, ChangeRequest, Finding, Lesson, Plan, ProblemType, ReviewerOutput,
                     Severity, Verdict, WorkerOutput, ModelResult)
from tools.evaluate import HoldoutVault, higher_is_better, meets
from tools.models import COMPLEXITY

DEFAULT_CLUSTER_THRESHOLD = 0.25
FALLBACK_ORDER = [("add_gradient_boosting", {}), ("add_model", {"name": "random_forest"}), ("add_ensemble", {}),
                  ("increase_search", {}), ("apply_log_transform", {}), ("add_model", {"name": "neural_network"})]


class Reviewer:
    def __init__(self, cfg: dict, knowledge_dir: str, llm: LLMClient | None = None):
        self.cfg, self.llm = cfg, llm or NullLLM()
        self.lessons_path = Path(knowledge_dir) / "reviewer_lessons.json"

    def lessons(self) -> list[Lesson]:
        return [Lesson(**l) for l in load_json(self.lessons_path, [])]

    # -- helpers --
    def _score(self, plan: Plan, r: ModelResult):
        return r.metrics.get(plan.primary_metric)

    @staticmethod
    def _cv(r: ModelResult):
        return r.cv_dev_mean

    def select_best(self, plan: Plan, w: WorkerOutput) -> ModelResult | None:
        """Rank by repeated CV over all non-holdout rows when every candidate has it (steadier than one validation split);
        otherwise fall back to the validation split."""
        cands = [r for r in w.results if r.error is None and r.name != "baseline" and self._score(plan, r) is not None]
        if cands and all(self._cv(r) is not None for r in cands) and plan.problem_type != ProblemType.clustering:
            sign = 1 if plan.higher_is_better else -1
            top = max(cands, key=lambda r: sign * r.cv_dev_mean)
            se = (top.cv_dev_std or 0.0) / math.sqrt(max(top.cv_dev_n or 1, 1))
            within = [r for r in cands if sign * (top.cv_dev_mean - r.cv_dev_mean) <= max(se, 1e-9)]
            return min(within, key=lambda r: (COMPLEXITY.get(r.name, 3), -sign * r.cv_dev_mean))
        if plan.problem_type == ProblemType.clustering:
            cands = [r for r in cands if r.diagnostics.get("predictable")] or cands
        if not cands: return None
        sign = 1 if plan.higher_is_better else -1
        top = max(cands, key=lambda r: sign * self._score(plan, r))
        se = (top.cv_scores_std or 0.005) / math.sqrt(self.cfg["cv_folds"]) if top.cv_scores_std is not None else 0.005
        within = [r for r in cands if sign * (self._score(plan, top) - self._score(plan, r)) <= max(se, 1e-9)]
        return min(within, key=lambda r: (COMPLEXITY.get(r.name, 3), -sign * self._score(plan, r)))

    def threshold(self, plan: Plan, req_threshold):
        if req_threshold is not None: return req_threshold
        return DEFAULT_CLUSTER_THRESHOLD if plan.problem_type == ProblemType.clustering else None

    # -- phase 1: checks that need only the Worker output --
    def pre_review(self, plan: Plan, w: WorkerOutput, profile: dict, req_threshold) -> ReviewerOutput:
        F, CR, applied = [], [], []
        def add(check, sev, ev): F.append(Finding(check=check, severity=sev, evidence=ev))
        best = self.select_best(plan, w)
        pm, hib = plan.primary_metric, plan.higher_is_better
        if w.errors:
            add("execution", Severity.warning, "; ".join(w.errors)[:400])
        if best is None:
            add("execution", Severity.critical, "No model trained successfully")
            CR.append(ChangeRequest(action="add_model", detail="Add a simple robust model", params={"name": "random_forest"}))
            return ReviewerOutput(iteration=plan.iteration, verdict=Verdict.revise, meets_criteria=False, findings=F, change_requests=CR,
                                  summary_for_user="Training failed for every model.")
        val_split = self._score(plan, best)
        cvm = self._cv(best)
        # goal fit uses the steadier CV estimate when available; the single validation split is reported alongside
        val = cvm if cvm is not None and plan.problem_type != ProblemType.clustering else val_split
        thr = self.threshold(plan, req_threshold)
        # baseline margin
        base = w.baseline_metrics.get(pm)
        if base is not None and plan.problem_type != ProblemType.clustering:
            gain = (val - base) if hib else (base - val)
            if gain < 0.02 * (1 if hib else max(abs(base), 1e-9)):
                add("beats_baseline", Severity.critical, f"{best.name} {pm}={val:.4f} vs baseline {base:.4f}: no meaningful margin")
            else:
                add("beats_baseline", Severity.info, f"{best.name} {pm}={val:.4f} vs baseline {base:.4f} (+{gain:.4f})")
        # does tuning beat what default models give for free?
        refs = [b for b in w.reference_baselines if b.get("cv_dev_mean") is not None and b["name"] != "baseline"]
        if refs and cvm is not None and plan.problem_type != ProblemType.clustering:
            sgn = 1 if hib else -1
            bd = max(refs, key=lambda b: sgn * b["cv_dev_mean"]); margin = sgn * (cvm - bd["cv_dev_mean"])
            se_ = (best.cv_dev_std or 0) / math.sqrt(max(best.cv_dev_n or 1, 1))
            if margin <= se_:
                add("beats_defaults", Severity.warning, f"{best.name} CV {pm}={cvm:.4f} is not clearly better than untuned default {bd['name']} ({bd['cv_dev_mean']:.4f}); more tuning is unlikely to help, so look at the data and features instead")
                if not plan.engineered_features:
                    CR.append(ChangeRequest(action="engineer_features", detail="Tuning does not beat untuned defaults: derive new features (title-like tokens, code prefixes, missing flags, count totals) instead of searching more"))
            else:
                add("beats_defaults", Severity.info, f"{best.name} CV {pm}={cvm:.4f} beats the best untuned default {bd['name']} ({bd['cv_dev_mean']:.4f}) by {margin:.4f}")
        # goal fit
        meets_val = meets(pm, val, thr) if thr is not None else not any(f.check == "beats_baseline" and f.severity == Severity.critical for f in F)
        if cvm is not None and plan.problem_type != ProblemType.clustering:
            add("goal_fit", Severity.info if meets_val else Severity.warning,
                f"cross-validated {pm}={cvm:.4f} +/- {best.cv_dev_std or 0:.4f} over all non-holdout rows (single validation split {val_split:.4f}) "
                f"{'meets' if meets_val else 'misses'} target {thr}")
        else:
            add("goal_fit", Severity.info if meets_val else Severity.warning,
                f"validation {pm}={val:.4f} {'meets' if meets_val else 'misses'} target {thr}")
        # overfitting
        tr_s = best.train_metrics.get(pm)
        if tr_s is not None and plan.problem_type != ProblemType.clustering:
            gap = (tr_s - val_split) if hib else (val_split - tr_s)
            if gap > 0.15:
                add("overfitting", Severity.warning, f"train {pm}={tr_s:.4f} vs val {val_split:.4f} (gap {gap:.3f})")
                CR.append(ChangeRequest(action="regularize", detail="Large train/validation gap: restrict model capacity/hyperparameter ranges"))
        if best.cv_scores_std is not None and abs(best.cv_scores_mean or 0) > 0 and best.cv_scores_std / abs(best.cv_scores_mean) > 0.1:
            add("cv_variance", Severity.warning, f"CV std {best.cv_scores_std:.4f} on mean {best.cv_scores_mean:.4f}")
        # leakage
        if plan.problem_type != ProblemType.clustering:
            if val_split > 0.99:
                add("leakage", Severity.warning, f"Suspiciously high validation {pm}={val_split:.4f}")
            imp = best.feature_importances
            if imp and sum(imp.values()) > 0:
                top, v = max(imp.items(), key=lambda kv: kv[1]); share = v / sum(imp.values())
                if share > 0.9 and len(imp) > 2:
                    base_col = top.split("__")[0]
                    add("leakage", Severity.critical, f"Feature '{top}' carries {share:.0%} of importance: likely target leakage")
                    CR.append(ChangeRequest(action="drop_column", detail=f"Drop dominant feature {base_col} (suspected leakage)", params={"column": base_col}))
        for lw in plan.leakage_warnings:
            add("leakage", Severity.info, f"Planner flagged and handled: {lw}")
        # split appropriateness
        st = plan.split_strategy.type
        if plan.problem_type != ProblemType.clustering:
            if profile.get("datetime_columns") and st != "time":
                add("split", Severity.critical, "Datetime column present but split is not time-based")
                CR.append(ChangeRequest(action="use_time_split", detail="Switch to time-based split"))
            elif profile.get("entity_columns") and st != "group" and not profile.get("datetime_columns"):
                add("split", Severity.critical, f"Repeated entity column(s) {profile['entity_columns']} but split is not group-based")
                CR.append(ChangeRequest(action="use_group_split", detail=f"Switch to group split on {profile['entity_columns'][0]}", params={"column": profile["entity_columns"][0]}))
            elif profile.get("minority_fraction", 1) < 0.2 and st not in ("stratified", "stratified_kfold", "time", "group"):
                add("split", Severity.warning, "Imbalanced classes without stratification")
                CR.append(ChangeRequest(action="use_stratified_split", detail="Use stratified split"))
        if w.split_summary.get("group_overlap"):
            add("leakage", Severity.critical, f"{w.split_summary['group_overlap']} groups appear in both train and validation")
        # reproducibility
        if not (w.code_path and Path(w.code_path).exists()) or not best.artifact_path or not Path(best.artifact_path).exists():
            add("reproducibility", Severity.critical, "Saved code or model artifact missing")
        else:
            add("reproducibility", Severity.info, f"Code at {w.code_path}, seed {plan.seed} logged, artifact saved")
        # clustering-specific
        if plan.problem_type == ProblemType.clustering:
            ari = best.diagnostics.get("stability_ari")
            if ari is not None and ari < 0.6:
                add("cluster_stability", Severity.warning, f"Bootstrap ARI {ari:.2f} < 0.6: clusters unstable")
            sizes = best.diagnostics.get("cluster_sizes", {})
            if sizes and min(sizes.values()) / max(sum(sizes.values()), 1) < 0.02:
                add("interpretability", Severity.warning, f"Tiny cluster(s): sizes {sizes}")
        # simplicity
        if best.name != max((r for r in w.results if r.error is None and r.name != "baseline" and self._score(plan, r) is not None),
                            key=lambda r: (1 if hib else -1) * self._score(plan, r)).name:
            add("practicality", Severity.info, f"Chose simpler {best.name}: within one standard error of the top scorer")
        # standing lessons
        ctx = context_tags(profile, plan); tags = plan_tags(plan)
        for ls in self.lessons():
            if ls.status != "standing" or not lesson_applies(ls.applies_when, ctx): continue
            applied.append(ls.id)
            if ls.expects and ls.expects not in tags:
                add("lesson", Severity.warning, f"Lesson {ls.id}: {ls.rule} (plan lacks '{ls.expects}'; evidence: {', '.join(ls.evidence[:3])})")
                CR.append(ChangeRequest(action=ls.action or TAG_ACTIONS.get(ls.expects, ""), detail=ls.rule, source=f"lesson:{ls.id}"))
            else:
                add("lesson", Severity.info, f"Lesson {ls.id} satisfied: {ls.rule}")
        # fallback change requests when goal is missed and nothing specific was raised
        if not meets_val and not any(c.source == "reviewer" and c.action != "regularize" for c in CR):
            done = {a for a in (m.name for m in plan.models)}
            for action, params in FALLBACK_ORDER:
                nm = params.get("name") or {"add_gradient_boosting": "gradient_boosting", "add_ensemble": "voting_ensemble"}.get(action)
                if nm and nm in done: continue
                if action == "increase_search" and (plan.search_iterations or 8) >= 24: continue
                if action == "apply_log_transform" and "log_transform" in plan_tags(plan): continue
                CR.append(ChangeRequest(action=action, detail=f"Target missed; try {action} {params or ''}".strip(), params=params)); break
        seen, uniq = set(), []
        for c in CR:
            key = (c.action, str(sorted(c.params.items())))
            if key not in seen: seen.add(key); uniq.append(c)
        return ReviewerOutput(iteration=plan.iteration, verdict=Verdict.revise, meets_criteria=meets_val, best_model=best.name,
                              validation_metric=val_split, cv_metric=cvm, findings=F, change_requests=uniq, lessons_applied=applied)

    # -- phase 2: fold in Benchmarker, evaluate holdout once, decide --
    def final_review(self, plan: Plan, w: WorkerOutput, pre: ReviewerOutput, bench: BenchmarkReport | None,
                     vault: HoldoutVault, req_threshold, max_iterations: int) -> ReviewerOutput:
        out = pre.model_copy(deep=True)
        F, CR = out.findings, out.change_requests
        out.benchmarker_ran = bench is not None and bench.iteration == plan.iteration
        if not out.benchmarker_ran:
            F.append(Finding(check="benchmarker", severity=Severity.critical, evidence="Benchmarker has not run on this iteration"))
        else:
            if bench.status != "ok":
                sev = Severity.critical if self.cfg.get("require_benchmarker") else Severity.warning
                F.append(Finding(check="benchmarker", severity=sev, evidence=f"Benchmark {bench.status}: {'; '.join(bench.notes)}"))
            for ch in bench.recommended_changes_for_planner:
                if not any(c.action == ch.action for c in CR) and ch.action:
                    CR.append(ch)
                    F.append(Finding(check="benchmark_gap", severity=Severity.info, evidence=ch.detail))
            if bench.team_percentile is not None:
                F.append(Finding(check="benchmark_percentile", severity=Severity.info, evidence=f"Team ranks at percentile {bench.team_percentile:.0f} vs reference notebooks"))
        blocking = [f for f in F if f.severity == Severity.critical]
        lesson_block = [c for c in CR if c.source.startswith("lesson:")] if plan.iteration < max_iterations else []
        thr = self.threshold(plan, req_threshold)
        approved = False
        if out.meets_criteria and not blocking and not lesson_block:
            best = next(r for r in w.results if r.name == out.best_model)
            hm = vault.evaluate(best.artifact_path, plan.iteration)
            out.holdout_metrics = hm
            hv = hm.get(plan.primary_metric)
            if thr is None or (hv is not None and meets(plan.primary_metric, hv, thr)):
                approved = True
                F.append(Finding(check="holdout", severity=Severity.info, evidence=f"Holdout {plan.primary_metric}={hv:.4f} confirms validation"))
            else:
                F.append(Finding(check="holdout", severity=Severity.critical, evidence=f"Holdout {plan.primary_metric}={hv} misses target {thr} (validation {out.validation_metric:.4f})"))
                out.meets_criteria = False
                if not CR:
                    CR.append(ChangeRequest(action="regularize", detail="Validation/holdout gap: restrict capacity and widen search"))
                    CR.append(ChangeRequest(action="increase_search", detail="More thorough search for a stable optimum"))
        elif out.meets_criteria:
            F.append(Finding(check="holdout", severity=Severity.info, evidence="Holdout not evaluated: unresolved blocking findings or standing-lesson change requests"))
        out.change_requests = [c for c in CR if c.action]
        if approved:
            out.verdict = Verdict.approved
        elif plan.iteration >= max_iterations:
            out.verdict = Verdict.failed
        else:
            out.verdict = Verdict.revise
        out.summary_for_user = self._summary(out, plan)
        return out

    def _summary(self, o: ReviewerOutput, plan: Plan) -> str:
        t = f"Verdict {o.verdict.value}. Best model {o.best_model} with validation {plan.primary_metric}={o.validation_metric}."
        if o.holdout_metrics: t += f" Holdout: {o.holdout_metrics.get(plan.primary_metric)}."
        if o.change_requests and o.verdict != Verdict.approved:
            t += " Requested changes: " + "; ".join(c.detail for c in o.change_requests[:4])
        return polish(self.llm, t, "Rewrite for a non-technical user in 3 sentences max.")
