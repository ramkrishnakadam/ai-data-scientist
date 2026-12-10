"""Orchestration: User goal -> Planner -> Worker -> Reviewer(pre) -> Benchmarker -> Reviewer(final) -> publish | back to Planner.
Plain-Python state machine over a shared RunState (a LangGraph wrapper can call `step` unchanged)."""
from __future__ import annotations
import re, shutil, time
from pathlib import Path
import pandas as pd
import yaml
from agents.benchmarker import Benchmarker
from agents.critic import Critic, apply_critique
from agents.planner import Planner
from agents.reviewer import Reviewer
from agents.worker import Worker
from data_source import LocalFileSource
from llm_client import LLMClient, get_llm
from report import write_report
from iteration_notebook import build as build_iteration_notebook
from artifacts import write_iteration, write_changelog_and_manifest
from schemas import IterationRecord, Plan, RunState, UserRequest, Verdict
from tools.evaluate import HoldoutVault
from tools.profile_dataset import profile_dataset
from tools.split import carve_holdout, holdout_kind
from tracker import Tracker


def project_name(req: UserRequest, data_path: str) -> str:
    """Folder-safe project name: explicit > Kaggle slug > data file name."""
    raw = req.project_name or (req.benchmark_slug or req.kaggle_dataset or "").split("/")[-1] or Path(data_path).stem
    return re.sub(r"[^A-Za-z0-9_-]+", "-", raw).strip("-")[:60] or "project"


def load_config(path: str = "config.yaml") -> dict:
    return yaml.safe_load(open(path))


def _diff(old: Plan | None, new: Plan) -> list[str]:
    if old is None: return ["initial plan"]
    d = []
    for f in ("problem_type", "primary_metric", "class_weight_balanced", "group_column", "time_column", "search_iterations"):
        if getattr(old, f) != getattr(new, f): d.append(f"{f}: {getattr(old, f)} -> {getattr(new, f)}")
    if old.split_strategy.type != new.split_strategy.type: d.append(f"split: {old.split_strategy.type} -> {new.split_strategy.type}")
    if [m.name for m in old.models] != [m.name for m in new.models]: d.append(f"models: {[m.name for m in old.models]} -> {[m.name for m in new.models]}")
    if len(new.engineered_features) > len(old.engineered_features): d.append("engineered features added: " + ", ".join(e.name for e in new.engineered_features[len(old.engineered_features):]))
    elif old.model_dump(include={"feature_plan"}) != new.model_dump(include={"feature_plan"}): d.append("feature_plan changed")
    if old.models != new.models and [m.name for m in old.models] == [m.name for m in new.models]: d.append("hyperparameter spaces changed")
    return d


def run(req: UserRequest, cfg: dict | None = None, llm: LLMClient | None = None, kaggle=None, log=print) -> RunState:
    cfg = cfg or load_config(); llm = llm or get_llm(cfg.get("llm_backend", "auto"), cfg.get("llm_model"))
    max_it = req.max_iterations or cfg["max_iterations"]
    t_start = time.time()
    planner, worker = Planner(cfg, llm, kaggle), Worker(cfg)
    reviewer, bench = Reviewer(cfg, cfg["knowledge_dir"], llm), Benchmarker(cfg, cfg["knowledge_dir"], kaggle)
    critic = Critic(cfg, llm)
    log(f"[critic] LLM critic {'on (' + type(llm).__name__ + ', ' + getattr(llm, 'model', '') + ')' if critic.enabled else 'off (no LLM configured or llm_critic: false)'}")

    # --- Planner step 0/1: acquire, load, profile
    path, req, notes = planner.acquire(req)
    for n in notes: log(f"[planner] {n}")
    run_dir = Path(cfg["runs_dir"]) / f"{project_name(req, path)}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True); tracker = Tracker(str(run_dir)); log(f"[graph] run folder: {run_dir}")
    df = LocalFileSource(path).load().reset_index(drop=True)
    target, why = planner.pick_target(df, req)
    log(f"[planner] target = {target} ({why})")
    state = RunState(request=req, run_dir=str(run_dir), data_path=path)
    dropped_log = []
    if target:
        n_bad = int(df[target].isna().sum())
        if n_bad: df = df[df[target].notna()].reset_index(drop=True); dropped_log.append(f"Dropped {n_bad} rows with missing target")
    profile = profile_dataset(df, target); state.profile = profile
    plan = planner.create_plan(req, df, profile, target)
    if plan.time_column:
        ok = pd.to_datetime(df[plan.time_column], errors="coerce").notna()
        if (~ok).any(): dropped_log.append(f"Dropped {int((~ok).sum())} rows with unparseable '{plan.time_column}'"); df = df[ok].reset_index(drop=True)
    log(f"[planner] {plan.problem_type.value}; split={plan.split_strategy.type}; metric={plan.primary_metric}; models={[m.name for m in plan.models]}")
    tracker.log("seeds", seed=plan.seed, dropped=dropped_log)

    vault, dev, hkind = None, None, None
    prev_plan, prev_best, stalls = None, None, 0
    for it in range(1, max_it + 1):
        state.iteration = it; plan.iteration = it
        # holdout: carve once; re-carve only if the split family changes (time/group/random)
        if vault is None or holdout_kind(plan.split_strategy.type) != hkind:
            hkind = holdout_kind(plan.split_strategy.type)
            dev_i, hold_i = carve_holdout(df, plan.split_strategy.type, plan.target, plan.holdout_fraction, plan.seed, plan.group_column, plan.time_column)
            dev = df.iloc[dev_i].reset_index(drop=True)
            vault = HoldoutVault(df.iloc[hold_i].reset_index(drop=True), plan.target, plan.problem_type.value, run_dir / "holdout_evaluations.jsonl")
            if it > 1: log(f"[graph] holdout re-carved because split family changed to '{hkind}'")
        rec = IterationRecord(iteration=it, plan=plan, plan_diff=_diff(prev_plan, plan) + ([f"holdout re-carved ({hkind})"] if it > 1 and vault and prev_plan and holdout_kind(prev_plan.split_strategy.type) != hkind else []))
        log(f"\n=== Iteration {it}/{max_it} ===  plan changes: {rec.plan_diff}")
        w = worker.run(plan, dev, run_dir); rec.worker = w
        for r in w.results:
            tracker.log("metrics", name=f"it{it}/{r.name}", metrics=r.metrics)
            log(f"[worker] {r.name:20s} {r.metrics.get(plan.primary_metric) if r.metrics else r.error}")
        pre = reviewer.pre_review(plan, w, profile, req.threshold)
        crit = critic.run(req, plan, w, pre, profile); rec.critique = crit
        if crit.status != "skipped":
            log(f"[critic] {crit.status}: {len(crit.concerns)} concern(s), suggested {[c.action for c in crit.suggested_changes]}, "
                f"cancelled {[k.action for k in crit.cancelled]}" + (f", refused {len(crit.rejected)}" if crit.rejected else "") + (f" ({crit.error})" if crit.error else ""))
        pre = apply_critique(pre, crit); rec.review_pre = pre
        bm = bench.run(req, plan, w, pre, profile); rec.benchmark = bm
        log(f"[benchmarker] status={bm.status} notebooks={len(bm.reference_notebooks)} percentile={bm.team_percentile} new_lessons={[l.id for l in bm.lessons]}")
        fin = reviewer.final_review(plan, w, pre, bm, vault, req.threshold, max_it); rec.review_final = fin
        log(f"[reviewer] {fin.verdict.value}: {fin.summary_for_user}")
        state.history.append(rec)
        write_iteration(run_dir, rec, state.history[-2] if len(state.history) > 1 else None,
                        {"profile": profile, "notes": notes + [f"Target `{target}`: {why}"] + dropped_log}, bench.last_merge)
        if cfg.get("iteration_notebooks", True):
            try:
                nb_path = run_dir / f"iter_{it}" / f"iteration_{it}_notebook.ipynb"
                errs = build_iteration_notebook(state, rec, state.history[-2] if len(state.history) > 1 else None, run_dir, cfg, nb_path)
                log(f"[notebook] {nb_path}" + (f"  ({len(errs)} cell error(s): {errs[:2]})" if errs else ""))
            except Exception as e:   # a notebook problem must never kill the run
                log(f"[notebook] skipped for iteration {it}: {type(e).__name__}: {e}")
        cur = fin.validation_metric
        if cur is not None and state.best_iteration is None or (cur is not None and _better(plan, cur, _val(state, state.best_iteration))):
            state.best_iteration = it
        if fin.verdict == Verdict.approved:
            state.final_verdict, state.stop_reason = Verdict.approved, "Reviewer approved after Benchmarker run and holdout confirmation"; break
        if fin.verdict == Verdict.failed:
            state.final_verdict, state.stop_reason = Verdict.failed, f"Reached max_iterations={max_it}"; break
        if cur is not None and prev_best is not None and abs(cur - prev_best) < cfg["epsilon"] and not _better(plan, cur, prev_best, 0):
            stalls += 1
        elif cur is not None and prev_best is not None and not _better(plan, cur, prev_best, cfg["epsilon"]):
            stalls += 1
        else:
            stalls = 0
        prev_best = cur if prev_best is None or _better(plan, cur, prev_best, 0) else prev_best
        if stalls >= 2:
            state.final_verdict, state.stop_reason = Verdict.failed, "No improvement beyond epsilon for two consecutive iterations"; break
        if req.time_budget_minutes and (time.time() - t_start) / 60 > req.time_budget_minutes:
            state.final_verdict, state.stop_reason = Verdict.failed, "Time budget exhausted"; break
        new_plan = planner.revise(plan, fin.change_requests, profile, df)
        if new_plan.changes_from_previous_plan and all(": declined" in c for c in new_plan.changes_from_previous_plan):
            state.final_verdict, state.stop_reason = Verdict.failed, "Planner declined every change request; nothing left to try"; rec.plan_diff.append("no further changes possible"); break
        if not new_plan.changes_from_previous_plan:
            state.final_verdict, state.stop_reason = Verdict.failed, "No change requests to act on"; break
        prev_plan, plan = plan, new_plan
    else:
        state.final_verdict, state.stop_reason = Verdict.failed, f"Reached max_iterations={max_it}"
    _publish(state, run_dir)
    log(f"\n[done] {state.final_verdict.value}: {state.stop_reason}\nReport: {run_dir / 'report.md'}")
    return state


def _val(state: RunState, i):
    return state.history[i - 1].review_final.validation_metric if i else None


def _better(plan: Plan, a, b, eps=0.0):
    if b is None: return True
    return (a - b) > eps if plan.higher_is_better else (b - a) > eps


def _publish(state: RunState, run_dir: Path):
    rec = state.history[state.best_iteration - 1] if state.best_iteration else state.history[-1]
    approved = state.final_verdict == Verdict.approved
    if approved: rec = state.history[-1]
    best = next((r for r in rec.worker.results if r.name == rec.review_final.best_model), None)
    final = run_dir / "final"; final.mkdir(exist_ok=True)
    if best and best.artifact_path:
        shutil.copy(best.artifact_path, final / "model_pipeline.joblib")
    (run_dir / "run_history.json").write_text(state.model_dump_json(indent=2))
    write_report(state, rec, best, approved, run_dir / "report.md")
    src_nb = run_dir / f"iter_{rec.iteration}" / f"iteration_{rec.iteration}_notebook.ipynb"
    if src_nb.exists(): shutil.copy(src_nb, run_dir / "final_notebook.ipynb")
    write_changelog_and_manifest(run_dir, state.history)
