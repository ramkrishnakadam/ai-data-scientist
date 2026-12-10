---
name: run-notebook
description: Template-style, fully executed Jupyter notebook for every iteration of a run (iteration_notebook.py, nbexec.py, make_notebook.py). Use when the user wants to read the code, see EDA and model results for an iteration, change the notebook layout, or rebuild notebooks for an old run.
---

# Iteration notebooks

Every iteration automatically writes `iter_N/iteration_N_notebook.ipynb`; the best/approved one is copied to `final_notebook.ipynb`. Rebuild for an old run: `.venv/bin/python make_notebook.py runs/<project>_<timestamp> [--iteration N]`. Disable with `iteration_notebooks: false` in `config.yaml`. Supervised runs only (clustering raises NotImplementedError and the run continues).

The layout copies `tmp/AIML_Project_1_Filled.ipynb` (the user's template): Problem Statement (Business Context, Objective, Data Dictionary) -> About This Iteration (what changed, from the Planner/Reviewer) -> libraries -> loading -> Data Overview (head/tail, shape, types, summary, missing, duplicates) -> Data Preprocessing -> split (holdout first) -> EDA utility functions, **univariate**, **bivariate** and **multivariate** analysis -> Missing Value Treatment (train statistics) -> Model Building (baseline + each model in the plan, train and validation confusion matrix and metrics, comparison tables) -> Hyperparameter Tuning (search space, best params, CV score, tuned performance) -> Final Model Selection (comparison, final model, permutation importance, recorded holdout result) -> Reviewer and Benchmarker Assessment -> Business Insights and Recommendations. Each section ends with an **Observations** block.

## How it works
- `nbexec.Notebook` runs every code cell in-process while the notebook is built and stores stdout, tables and matplotlib figures as outputs, so the file is "filled" like the template.
- Observations are written from the numbers each cell just produced, never typed by hand. Keep it that way: add a computed bullet, not a fixed claim.
- Optional inputs: `--business-context` (text or .md path) and `--data-dictionary` (.md path). Without them the notebook says the section was auto-generated.

## Rules that must hold
- **The notebook never touches holdout labels.** `holdout` rows are deleted right after the split; the holdout section shows the Reviewer's recorded result from `holdout_evaluations.jsonl` (metrics and confusion matrix). Do not evaluate the holdout in the notebook: that would be a second evaluation.
- EDA and ranking use training rows only. Categorical columns with more than 30 levels are excluded from association tests.
- The tuned models reuse the Worker's best parameters (`RUN_SEARCH = False`); set it to True to re-run the search. **Reproducibility is tested**: notebook validation metrics must equal the Worker's exactly (`test_notebook_reproduces_worker_metrics_exactly`). The preprocessing column order must match `tools/features.py` (log columns are sorted alphabetically there); a mismatch once changed random-forest scores.
- After changing the builder, run the pytest suite and rebuild a real run's notebooks, then compare against `iter_N/worker/results.json`.
