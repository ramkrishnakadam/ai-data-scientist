---
name: reviewer-agent
description: Role, rules and artifacts of the Reviewer agent (agents/reviewer.py). Use when changing review checks, verdict logic, holdout handling, standing-lesson enforcement, or Reviewer outputs.
---

# Reviewer (agents/reviewer.py)

Skeptical, independent evaluator representing the user's goal. Two phases per iteration:
1. `pre_review` (before the Benchmarker): checks that need only Worker output.
2. `final_review` (after the Benchmarker): folds in the benchmark report, evaluates the holdout, decides.

## Checks
Goal fit; holdout confirmation (holdout, not validation, decides approval); overfitting (train/val gap, CV variance); leakage (suspicious scores, dominant feature, groups on both sides); beats baseline by a margin; split appropriateness (time, group, imbalance); reproducibility (saved code, artifact, seed); practicality (pick the simpler model within one standard error); clustering stability and interpretability. Unmet goals always produce at least one actionable change request.

## Rules
- Verdicts: `APPROVED`, `REVISE`, `FAILED_MAX_ITERATIONS`.
- **Only the Reviewer touches the holdout**, through `HoldoutVault.evaluate`, which raises on a second call in the same iteration.
- The holdout is evaluated only when validation passes and no critical finding or standing-lesson request blocks approval.
- Must confirm the Benchmarker ran on the current iteration before approving. If `require_benchmarker` is true, a skipped benchmark blocks approval.
- Loads `knowledge/reviewer_lessons.json` every run; each applicable **standing** lesson whose technique is missing from the plan becomes a lesson-sourced change request that blocks approval until the Planner adopts it (not on the last iteration).
- Never sees Kaggle tools. Output is `ReviewerOutput`.

## Artifacts per iteration (`iter_N/reviewer/`)
`pre_review.json`, `final_review.json`, `changes.md` (verdict, findings by severity, requests to the Planner, issues resolved and new since the last iteration, verdict and metric movement).
