from __future__ import annotations
from pathlib import Path
from schemas import RunState, Verdict


def write_report(state: RunState, rec, best, approved: bool, path: Path):
    req, plan, prof = state.request, rec.plan, state.profile
    fin = rec.review_final
    L = [f"# Run report", ""]
    if not approved:
        L += ["> **NOT APPROVED: this result does NOT meet the success criteria.** " + state.stop_reason, ""]
    L += ["## Problem framing", f"- Goal: {req.user_goal}", f"- Problem type: **{plan.problem_type.value}**, target: `{plan.target}`",
          f"- Primary metric: `{plan.primary_metric}`" + (f", threshold {req.threshold}" if req.threshold is not None else ""),
          f"- Verdict: **{state.final_verdict.value}** ({state.stop_reason})", f"- Data: `{state.data_path}`", ""]
    L += ["## Data profile", f"- {prof['n_rows']} rows x {prof['n_cols']} columns; {prof['duplicate_rows']} duplicate rows",
          f"- Datetime columns: {prof['datetime_columns'] or 'none'}; entity columns: {prof['entity_columns'] or 'none'}; ID columns: {prof['id_columns'] or 'none'}"]
    if "class_balance" in prof: L.append(f"- Class balance: {prof['class_balance']}")
    if prof.get("leakage_suspects"): L.append(f"- Leakage suspects: {prof['leakage_suspects']}")
    L += ["", "## Split strategy", f"**{plan.split_strategy.type}**: {plan.split_strategy.justification}",
          f"- Holdout fraction {plan.holdout_fraction} (never seen by the Worker; evaluated only by the Reviewer). Seed {plan.seed}.", ""]
    L += ["## Feature engineering", "| column | action | detail |", "|---|---|---|"]
    for a in plan.feature_plan:
        d = ", ".join(x for x in [a.imputation and f"impute={a.imputation}", a.encoding and f"enc={a.encoding}", a.scaling and f"scale={a.scaling}",
                                  a.transform and f"transform={a.transform}", a.datetime_decompose and "datetime decomposition", a.reason] if x)
        L.append(f"| {a.column} | {a.action} | {d} |")
    L += ["", "## Models across iterations", f"| iter | model | {plan.primary_metric} (val) | cv mean | cv std | train time (s) | best params |", "|---|---|---|---|---|---|---|"]
    for h in state.history:
        for r in h.worker.results:
            v = r.metrics.get(plan.primary_metric)
            L.append(f"| {h.iteration} | {r.name} | {v if v is None else round(v, 4)} | {r.cv_scores_mean and round(r.cv_scores_mean, 4)} | {r.cv_scores_std and round(r.cv_scores_std, 4)} | {r.train_time:.1f} | {r.best_params or r.error or ''} |")
    L += ["", "## Iteration log", ""]
    for h in state.history:
        L.append(f"- **Iteration {h.iteration}**: {h.review_final.verdict.value}. Plan changes: {h.plan_diff}. Requests: {[c.action for c in h.review_final.change_requests]}. Lessons applied: {h.review_final.lessons_applied}")
    L += ["", "## Final model", f"- `{fin.best_model}` validation {plan.primary_metric} = {fin.validation_metric}"]
    L.append(f"- **Holdout metrics:** {fin.holdout_metrics}" if fin.holdout_metrics else "- Holdout: not evaluated for this model (no approval attempt reached it).")
    if best and best.feature_importances:
        L += ["", "## Feature importances (top 15)", "| feature | importance |", "|---|---|"] + [f"| {k} | {v:.4f} |" for k, v in list(best.feature_importances.items())[:15]]
    bm = rec.benchmark
    if bm:
        L += ["", "## Benchmark vs public Kaggle notebooks", f"- Status: {bm.status}; team percentile: {bm.team_percentile}; reference range: {bm.reference_score_range}",
              f"- Techniques missed: {bm.techniques_missed}; unique to team: {bm.techniques_unique_to_team}", f"- Reviewer audit: {bm.reviewer_audit.model_dump()}"]
        for n in bm.reference_notebooks: L.append(f"  - [{n.title or n.ref}]({n.url}) by {n.author}, score {n.score}")
        L += [f"  - Notes: {n}" for n in bm.notes]
    crits = [h.critique for h in state.history if h.critique and h.critique.status != "skipped"]
    if crits:
        L += ["", "## LLM critic (advisory)", "_A second opinion from an LLM. It cannot approve or block; approval comes only from the rule checks and the holdout._", ""]
        for c in crits:
            L.append(f"**Iteration {c.iteration}** ({c.status}{', ' + c.model if c.model else ''})" + (f": {c.error}" if c.error else ""))
            L += [f"- [{f.severity.value}] {f.check.removeprefix('llm_critic:')}: {f.evidence}" for f in c.concerns]
            L += [f"- Suggested `{s.action}`: {s.detail}" for s in c.suggested_changes]
            L += [f"- Cancelled rule request `{k.action}`: {k.reason}" for k in c.cancelled]
            L += [f"- Guardrail: {r}" for r in c.rejected]
            if c.domain_notes: L.append(f"- Notes: {c.domain_notes}")
            L.append("")
    L += ["", "## Limitations and risks"] + [f"- [{f.severity.value}] {f.check}: {f.evidence}" for f in fin.findings if f.severity.value != "info"]
    L += ["- Hyperparameter search is a small random search; metrics are single-run, seed-dependent.", ""]
    L += ["## Reload and use", "```python", "import joblib, pandas as pd", f"pipe = joblib.load('{(Path(state.run_dir) / 'final' / 'model_pipeline.joblib')}')",
          f"X = pd.read_csv('new_data.csv')[{[a.column for a in plan.feature_plan if a.action == 'use']}]", "preds = pipe.predict(X)", "```", ""]
    path.write_text("\n".join(L))
