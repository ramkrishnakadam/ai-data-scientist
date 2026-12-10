---
name: benchmarker-agent
description: Role, rules and artifacts of the Benchmarker agent (agents/benchmarker.py). Use when changing how Kaggle notebooks are compared, how lessons are created or promoted, how the Reviewer is audited, or the evaluation suite in benchmarks/.
---

# Benchmarker (agents/benchmarker.py)

Independent auditor and Reviewer coach. Never trains the final model and never edits the plan directly.

## Steps
1. Fetch: `kaggle_tools.list_notebooks(slug, sort_by="voteCount")` and `pull_notebook(ref)`; credentials from `~/.kaggle` or env vars, never hardcoded.
2. Extract per notebook (technique tags, models, score parsed from outputs). Stored in `knowledge/kaggle_knowledge_base.json` keyed by dataset and problem type.
3. Compare: team percentile, techniques missed (used by >= 2 notebooks), techniques unique to the team, whether the split matches consensus.
4. Audit the Reviewer: flag false approvals (approved, but team is low percentile and misses known techniques) and false rejections (threshold above the best reference score).
5. Coach: convert each gap into a `Lesson`, deduplicate by id, merge evidence into `knowledge/reviewer_lessons.json`. A lesson is a `candidate` until >= 2 notebooks cite it, then `standing`.

## Rules
- Respect Kaggle terms: store only tags, scores, author and URL. **Never store or republish notebook code, never copy code into the Worker, never use leaderboard test labels.** The goal is better judgment, not copied solutions.
- No slug or credentials: status `skipped` with the reason; the run continues unless `require_benchmarker` is true.
- Plain-English tags map to change-request actions through `agents/common.py` (`TAG_ACTIONS`); keep that vocabulary shared with Planner and Reviewer.
- Output is `BenchmarkReport`.

## Artifacts per iteration (`iter_N/benchmarker/`)
`benchmark_report.json`, `reference_notebooks.json`, `lessons_added.json` (proposed plus added/updated/promoted ids), `changes.md`.

## Evaluation suite
`python -m benchmarks.runner [--only slug ...]` runs the loop on several Kaggle datasets and writes `benchmark_scorecard.md` plus versioned history. Report underperformers; do not cherry-pick. Not yet validated against real Kaggle runs; the dataset slugs in `SUITE` may need correcting.
