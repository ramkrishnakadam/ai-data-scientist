"""Per-iteration artifacts. Every agent gets its own folder in iter_N/ holding what it produced
and a changes.md describing what it did differently from the previous iteration:

  iter_N/planner/     plan.json, changes.md (+ data_profile.json, acquisition.md on iteration 1)
  iter_N/worker/      results.json, model_comparison.csv, changes.md, code/, artifacts/*.joblib, logs
  iter_N/reviewer/    pre_review.json, final_review.json, changes.md
  iter_N/benchmarker/ benchmark_report.json, reference_notebooks.json, lessons_added.json, changes.md
  iter_N/SUMMARY.md   all four agents on one page
run root: CHANGELOG.md (every agent, every iteration), manifest.json (all files)"""
from __future__ import annotations
import json
from pathlib import Path
from schemas import IterationRecord

SEV_ORDER = {"critical": 0, "warning": 1, "info": 2}


def _j(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str))


def _fmt(v):
    return "n/a" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v)


def _planner(d: Path, rec: IterationRecord, prev: IterationRecord | None, extra: dict) -> str:
    d.mkdir(parents=True, exist_ok=True)
    p = rec.plan
    _j(d / "plan.json", json.loads(p.model_dump_json()))
    L = [f"# Planner: iteration {rec.iteration}", "",
         f"- Problem type: `{p.problem_type.value}`; target `{p.target}`; primary metric `{p.primary_metric}`",
         f"- Split: `{p.split_strategy.type}`: {p.split_strategy.justification}",
         f"- Models: {[m.name for m in p.models]}; class weights: {p.class_weight_balanced}; search iterations: {p.search_iterations}",
         f"- Columns used: {sum(a.action == 'use' for a in p.feature_plan)}; dropped: {[a.column for a in p.feature_plan if a.action == 'drop']}", ""]
    if rec.iteration == 1:
        _j(d / "data_profile.json", extra.get("profile", {}))
        (d / "acquisition.md").write_text("# Data acquisition and target choice\n\n" + "\n".join(f"- {n}" for n in extra.get("notes", [])) + "\n")
        L += ["## Initial decisions", f"- {p.rationale}", f"- Leakage warnings: {p.leakage_warnings or 'none'}", "- Artifacts: `plan.json`, `data_profile.json`, `acquisition.md`"]
    else:
        L += ["## Changes made in response to the previous review", ""]
        L += [f"- {c}" for c in p.changes_from_previous_plan] or ["- none"]
        L += ["", "## Resulting plan diff", ""] + [f"- {c}" for c in rec.plan_diff]
    body = "\n".join(L) + "\n"
    (d / "changes.md").write_text(body); return body


def _worker(d: Path, rec: IterationRecord, prev: IterationRecord | None) -> str:
    d.mkdir(parents=True, exist_ok=True)
    w, pm = rec.worker, rec.plan.primary_metric
    _j(d / "results.json", json.loads(w.model_dump_json()))
    prev_res = {r.name: r for r in prev.worker.results} if prev else {}
    rows = ["model,%s,cv_mean,cv_std,cv_dev_mean,cv_dev_std,train_time_s,artifact" % pm]
    L = [f"# Worker: iteration {rec.iteration}", "", f"- Split: {w.split_summary}", f"- Dropped rows: {w.dropped_rows or 'none'}",
         f"- Code snapshot: `{w.code_path}`", f"- Errors: {w.errors or 'none'}; warnings: {w.warnings or 'none'}", "",
         f"## Models trained (validation {pm})", "", f"| model | {pm} (validation split) | CV {pm} (all non-holdout rows) | change vs prev iteration | best params | params changed? | artifact |", "|---|---|---|---|---|---|---|"]
    for r in w.results:
        v = r.metrics.get(pm); pr = prev_res.get(r.name)
        delta = "new model" if prev and not pr else ("" if not prev else (f"{v - pr.metrics.get(pm):+.4f}" if v is not None and pr and pr.metrics.get(pm) is not None else "n/a"))
        pchg = "" if not pr else ("yes" if pr.best_params != r.best_params else "no")
        rows.append(f"{r.name},{_fmt(v)},{_fmt(r.cv_scores_mean)},{_fmt(r.cv_scores_std)},{_fmt(r.cv_dev_mean)},{_fmt(r.cv_dev_std)},{r.train_time:.1f},{r.artifact_path or ''}")
        L.append(f"| {r.name} | {_fmt(v)} | {_fmt(r.cv_dev_mean)} +/- {_fmt(r.cv_dev_std)} | {delta} | {r.best_params or r.error or ''} | {pchg} | {Path(r.artifact_path).name if r.artifact_path else ''} |")
    (d / "model_comparison.csv").write_text("\n".join(rows) + "\n")
    if w.reference_baselines:
        L += ["", f"## Untuned default models (same rows, same preprocessing, CV {pm})", "", f"| model | CV {pm} | validation {pm} |", "|---|---|---|"]
        L += [f"| {b['name']} | {_fmt(b.get('cv_dev_mean'))} +/- {_fmt(b.get('cv_dev_std'))} | {_fmt(b.get('val_metric'))} |" for b in w.reference_baselines]
    L += ["", "Artifacts: `results.json`, `model_comparison.csv`, `code/` (exact code executed), `artifacts/*.joblib` (fitted pipelines), `stdout.log`, `stderr.log`", ""]
    body = "\n".join(L); (d / "changes.md").write_text(body); return body


def _reviewer(d: Path, rec: IterationRecord, prev: IterationRecord | None) -> str:
    d.mkdir(parents=True, exist_ok=True)
    _j(d / "pre_review.json", json.loads(rec.review_pre.model_dump_json()))
    f = rec.review_final; _j(d / "final_review.json", json.loads(f.model_dump_json()))
    if rec.critique and rec.critique.status != "skipped": _j(d / "llm_critique.json", json.loads(rec.critique.model_dump_json()))
    cur = {(x.check, x.severity.value) for x in f.findings if x.severity.value != "info"}
    old = {(x.check, x.severity.value) for x in prev.review_final.findings if x.severity.value != "info"} if prev else set()
    L = [f"# Reviewer: iteration {rec.iteration}", "", f"- **Verdict: {f.verdict.value}**; meets criteria: {f.meets_criteria}; best model `{f.best_model}`, validation {_fmt(f.validation_metric)}",
         f"- Holdout (evaluated once, only when validation passed and nothing blocked): {f.holdout_metrics or 'not evaluated'}",
         f"- Benchmarker had run on this iteration: {f.benchmarker_ran}; lessons applied: {f.lessons_applied or 'none'}", "", "## Findings", ""]
    L += [f"- **{x.severity.value}** `{x.check}`: {x.evidence}" for x in sorted(f.findings, key=lambda x: SEV_ORDER[x.severity.value])]
    L += ["", "## Change requests issued to the Planner", ""] + ([f"- `{c.action}` (from {c.source}): {c.detail}" for c in f.change_requests] or ["- none"])
    if prev:
        L += ["", "## Changes since previous review", f"- Issues resolved: {sorted(old - cur) or 'none'}", f"- New issues: {sorted(cur - old) or 'none'}",
              f"- Verdict: {prev.review_final.verdict.value} -> {f.verdict.value}", f"- Validation {rec.plan.primary_metric}: {_fmt(prev.review_final.validation_metric)} -> {_fmt(f.validation_metric)}"]
    L += ["", f"Summary for user: {f.summary_for_user}", ""]
    body = "\n".join(L); (d / "changes.md").write_text(body); return body


def _benchmarker(d: Path, rec: IterationRecord, prev: IterationRecord | None, merge: dict) -> str:
    d.mkdir(parents=True, exist_ok=True)
    b = rec.benchmark
    _j(d / "benchmark_report.json", json.loads(b.model_dump_json()))
    _j(d / "reference_notebooks.json", [n.model_dump() for n in b.reference_notebooks])
    _j(d / "lessons_added.json", {"lessons_proposed": [l.model_dump() for l in b.lessons], **merge})
    L = [f"# Benchmarker: iteration {rec.iteration}", "", f"- Status: **{b.status}** {b.notes or ''}",
         f"- Team score {_fmt(b.team_score)}; percentile vs reference notebooks: {_fmt(b.team_percentile)}; reference range {b.reference_score_range}",
         f"- Techniques top notebooks use that the team did not: {b.techniques_missed or 'none'}", f"- Techniques unique to the team: {b.techniques_unique_to_team or 'none'}",
         f"- Split matches consensus: {b.split_matches_consensus}",
         f"- Beats untuned default models (CV): {b.beats_default_baselines}; margin over best default: {_fmt(b.margin_over_best_default)}", f"- Reviewer audit: {b.reviewer_audit.model_dump()}", "", "## Reference notebooks (analysed locally, code not stored)", ""]
    L += [f"- [{n.title or n.ref}]({n.url}) by {n.author}: score {_fmt(n.score)}, techniques {n.techniques}" for n in b.reference_notebooks] or ["- none"]
    L += ["", "## Changes this iteration", f"- New lessons written to `reviewer_lessons.json`: {merge.get('added') or 'none'}",
          f"- Existing lessons updated with new evidence: {merge.get('updated') or 'none'}", f"- Promoted candidate -> standing: {merge.get('promoted') or 'none'}",
          f"- Recommended to Planner (via Reviewer): {[c.action for c in b.recommended_changes_for_planner] or 'none'}", ""]
    body = "\n".join(L); (d / "changes.md").write_text(body); return body


def write_iteration(run_dir: Path, rec: IterationRecord, prev: IterationRecord | None, extra: dict, merge: dict):
    it = Path(run_dir) / f"iter_{rec.iteration}"
    parts = [("Planner", _planner(it / "planner", rec, prev, extra)), ("Worker", _worker(it / "worker", rec, prev)),
             ("Reviewer", _reviewer(it / "reviewer", rec, prev)), ("Benchmarker", _benchmarker(it / "benchmarker", rec, prev, merge))]
    (it / "SUMMARY.md").write_text(f"# Iteration {rec.iteration}\n\n" + "\n\n---\n\n".join(b.replace("# ", "## ", 1) for _, b in parts))


def write_changelog_and_manifest(run_dir: Path, history: list[IterationRecord]):
    run_dir = Path(run_dir)
    L = ["# Changelog: what each agent did, iteration by iteration", ""]
    for rec in history:
        f, p = rec.review_final, rec.plan
        L += [f"## Iteration {rec.iteration}", "",
              f"- **Planner:** " + ("initial plan" if rec.iteration == 1 else "; ".join(p.changes_from_previous_plan) or "no changes"),
              f"- **Worker:** trained {[r.name for r in rec.worker.results]}; best {p.primary_metric} " +
              _fmt(max((r.metrics.get(p.primary_metric) for r in rec.worker.results if r.name != 'baseline' and r.metrics.get(p.primary_metric) is not None), default=None, key=lambda x: x if p.higher_is_better else -x)),
              f"- **Reviewer:** {f.verdict.value}; requested {[c.action for c in f.change_requests] or 'nothing'}; holdout {f.holdout_metrics or 'not evaluated'}",
              f"- **Benchmarker:** {rec.benchmark.status}; missed {rec.benchmark.techniques_missed or 'nothing'}; lessons {[l.id for l in rec.benchmark.lessons] or 'none'}", ""]
    (run_dir / "CHANGELOG.md").write_text("\n".join(L))
    man = {str(f.relative_to(run_dir)): f.stat().st_size for f in sorted(run_dir.rglob("*")) if f.is_file() and "mlruns" not in f.parts}
    _j(run_dir / "manifest.json", man)
