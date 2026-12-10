---
name: run-data-scientist
description: Run the four-agent AI data scientist (Planner, Worker, Reviewer, Benchmarker) on a local CSV/Parquet or a Kaggle dataset, and find its outputs. Use when asked to run, test or demo the pipeline, set up Kaggle credentials, or locate a run's artifacts.
---

# Run the four-agent data scientist

Loop: user goal -> Planner -> Worker -> Reviewer (pre-review) -> Benchmarker -> Reviewer (final verdict) -> publish, or back to the Planner. Stops on APPROVED, max iterations, time budget, or two stalled iterations.

## Setup
- `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
- Kaggle credentials (any one): `~/.kaggle/kaggle.json`, `~/.kaggle/access_token`, `KAGGLE_API_TOKEN`, or `KAGGLE_USERNAME` + `KAGGLE_KEY`. Check with `.venv/bin/kaggle datasets list -s titanic`.
- Competition-style datasets need rules accepted on the Kaggle site first; the tool prints the page to visit.

## Run
```
.venv/bin/python main.py --data data/x.csv --target y --goal "..." --metric f1 --threshold 0.85
.venv/bin/python main.py --kaggle yasserh/titanic-dataset --goal "predict survival" --target Survived --metric accuracy --threshold 0.8
.venv/bin/python main.py --kaggle "topic words" ...            # Planner searches Kaggle, picks most-voted match
.venv/bin/python main.py --data my.csv --benchmark-slug owner/dataset ...   # local data, benchmark against Kaggle
```
Exit code 0 = APPROVED, 2 = not approved. Tests: `.venv/bin/python -m pytest -q tests` (Kaggle is faked).

## Gotchas learned
- Pick clean dataset copies. `heptapod/titanic` has a mangled target (`2urvived`) and duplicate columns; `yasserh/titanic-dataset` works.
- A threshold the holdout cannot reach ends in `FAILED_MAX_ITERATIONS`; that is correct behaviour. Report it honestly, never cherry-pick.
- Validation can look far better than holdout on small data (Titanic: 0.89 vs 0.75). Say so.

## Outputs (`runs/<project>_<timestamp>/`)
`report.md`, `run_history.json`, `CHANGELOG.md`, `manifest.json`, `final/model_pipeline.joblib`, `holdout_evaluations.jsonl`, and `iter_N/{planner,worker,reviewer,benchmarker}/` (see each agent skill). Persistent knowledge lives in `knowledge/reviewer_lessons.json` and `knowledge/kaggle_knowledge_base.json`.
For a readable version of a run, use the `run-notebook` skill.
