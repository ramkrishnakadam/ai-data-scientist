# Three-Agent AI Data Scientist: Build Prompt

Paste this whole document as a prompt into your coding assistant to scaffold the system. It runs locally first, and is structured so it can be lifted into Databricks later.

## 1. Objective

Build a multi-agent system with four agents: **Planner**, **Worker**, **Reviewer**, and **Benchmarker**. Given a user goal and a tabular dataset, the system autonomously designs, trains, evaluates, and iterates on machine learning solutions until the user's success criteria are met or a maximum iteration count is reached. The Benchmarker independently validates the Reviewer's judgments against solutions that top Kaggle practitioners published for the same or similar datasets, and teaches the Reviewer what it missed.

## 2. Inputs

- `dataset_path`: CSV or Parquet file.
- `target_column`: the dependent variable to predict (optional for clustering).
- `user_goal`: plain-English goal, for example "predict churn with at least 85% F1".
- `success_criteria`: metric name and threshold, for example `{metric: "f1", threshold: 0.85}`.
- `max_iterations`: hard cap on loop cycles, default 5.
- `time_budget_minutes`: optional wall-clock cap.

## 3. Architecture

The loop is: **User goal → Planner → Worker → Reviewer → Benchmarker → Reviewer final verdict → (approved → Publish) or (changes needed → back to Planner)**. The Benchmarker feeds its findings to the Reviewer, and the Reviewer issues the final verdict.

Build it as a state machine (LangGraph preferred; a plain Python loop is acceptable) with a shared `RunState` object holding: the user goal, dataset profile, current plan, worker results, reviewer verdict, iteration number, and full history of every cycle.

All messages between agents must be **structured JSON validated with Pydantic**, never free text.

## 3b. Autonomous Kaggle mode

The agents do all Kaggle work themselves. No human downloads anything. In this mode, `dataset_path` is replaced by a `kaggle_dataset` slug, for example `blastchar/telco-customer-churn`, or by a plain-English topic the Planner resolves to a slug.

1. **Planner acquires the data.** It calls a `kaggle_tools.download_dataset(slug)` tool, built on the Kaggle API (`kaggle datasets download -d <slug> --unzip`), into a local `data/<slug>/` folder. If given only a topic, it first calls `kaggle_tools.search_datasets(query)`, then picks the most popular match by votes and usability score and records why.
2. **Planner profiles and plans.** From the downloaded files it identifies the target column and independent variables, then produces the plan exactly as in section 4.
3. **Worker builds the solution.** It trains and evaluates on the Planner's split, as in section 5.
4. **Reviewer checks the result** against the user's goal, as in section 6.
5. **Benchmarker pulls the existing Kaggle solutions** for the same dataset with `kaggle_tools.list_notebooks(slug, sort_by="voteCount")` and `kaggle_tools.pull_notebook(ref)`, compares the team's result against them, and feeds lessons back, as in section 6b.
6. **The loop repeats** until the Reviewer approves after the Benchmarker has run, or the iteration cap is hit.

**Setup the build must handle:** install the `kaggle` Python package, read credentials from `~/.kaggle/kaggle.json` or the `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables, and fail with a clear message if they are missing. Some datasets need the competition rules accepted on the Kaggle website first, so detect that error and tell the user exactly which page to visit. Cache downloads so reruns do not fetch again, and wrap every Kaggle call in retry with backoff for rate limits.

**Shared tool access:** the Planner and Benchmarker both get the `kaggle_tools` module. The Worker and Reviewer do not, so the Worker cannot copy solutions and the Reviewer stays independent of them.

## 4. Agent 1: Planner

**Role:** Senior data scientist who designs the experiment. It never trains models.

**Step 1, profile the data.** Before planning, call a deterministic `profile_dataset` tool that returns: row and column counts, dtype of every column, missingness per column, cardinality of categoricals, skew of numerics, correlation matrix, class balance (if classification), presence of a datetime column, presence of an entity or ID column with repeated values, and duplicate row count.

**Step 2, classify the problem.** Decide one of: regression, binary classification, multiclass classification, clustering (unsupervised), or time series forecasting. If the target is missing, route to clustering and use silhouette score and Davies-Bouldin instead of accuracy.

**Step 3, choose the split strategy.** Recommend exactly one, with a written justification:

- **Random split:** i.i.d. data, balanced target.
- **Stratified split:** classification with imbalanced classes.
- **Time-based split:** a datetime column exists and the task is predictive. Train on past, validate on future.
- **Group split:** repeated entities such as customers or devices, to prevent leakage across the same entity.
- **K-fold or stratified K-fold cross-validation:** small datasets.

Always reserve a **final holdout test set** (default 15%) that the Worker never sees. Only the Reviewer's evaluation tool touches it. Remaining data is split into train and validation.

**Step 4, feature engineering plan.** For every independent variable, specify: imputation method, encoding (one-hot, ordinal, target encoding with leakage guard), scaling, transforms (log, Box-Cox), datetime decomposition, interaction terms, and columns to drop (IDs, leakage suspects, near-constant). Flag any column that looks like it leaks the target.

**Step 5, model shortlist.** Choose from the supported families below, matched to the problem type:

- **Regression problems:** linear regression, ridge, lasso, decision tree regressor, random forest regressor, gradient boosting, neural network (MLP).
- **Classification problems:** logistic regression, decision tree, random forest, gradient boosting, neural network (MLP).
- **Clustering problems:** k-means, plus optionally DBSCAN or hierarchical clustering.

Include a simple baseline (mean predictor or majority class) so improvement is measurable. Specify a small hyperparameter search space per model.

**Planner output schema (JSON):** `problem_type`, `target`, `primary_metric`, `secondary_metrics`, `split_strategy` (type, parameters, justification), `holdout_fraction`, `feature_plan` (per-column actions), `models` (name, hyperparameter\_space), `leakage_warnings`, `rationale`, and `changes_from_previous_plan` (empty on first iteration).

**On later iterations**, the Planner receives the Reviewer's change requests and must address each one explicitly, either by changing the plan or by explaining why not.

## 5. Agent 2: Worker

**Role:** Execution engineer. It follows the plan exactly and does not improvise strategy.

**Responsibilities:**

- Implement the split exactly as specified, with a fixed random seed.
- Fit the preprocessing pipeline **on training data only**, then apply to validation and holdout, using scikit-learn `Pipeline` and `ColumnTransformer` to prevent leakage.
- Train every model in the shortlist, including the baseline.
- Run hyperparameter search (random search or Optuna) with cross-validation on the training set.
- Compute all primary and secondary metrics on the validation set.
- Record training time, feature importances (where available), and, for classification, the confusion matrix and calibration; for regression, residual diagnostics.
- Save each fitted model and pipeline as an artifact (joblib), plus the exact code executed.
- Run code in a sandboxed subprocess with a timeout; capture and return errors rather than crashing.

**Worker output schema (JSON):** `iteration`, `split_summary` (row counts, class balance per split), `results` (per model: metrics, best\_params, cv\_scores mean and std, train\_time, artifact\_path), `baseline_metrics`, `errors`, `warnings`, and `code_path`.

## 6. Agent 3: Reviewer

**Role:** Skeptical, independent evaluator who represents the user's goal.

**Checks:**

- **Goal fit:** does the best model meet the user's success criteria on validation?
- **Holdout confirmation:** if validation passes, run the best model once on the holdout set. Holdout performance, not validation, decides approval.
- **Overfitting:** large gap between train and validation, or high cross-validation variance.
- **Leakage:** suspiciously high scores, features that encode the target, preprocessing fitted on full data.
- **Beats baseline:** by a meaningful margin.
- **Split appropriateness:** was the split right for the data (time, groups, imbalance)?
- **Reproducibility:** can results be regenerated from saved code and seed?
- **Practicality:** model complexity versus gain; prefer the simpler model if scores are within one standard error.

**Verdict:** one of `APPROVED`, `REVISE`, or `FAILED_MAX_ITERATIONS`.

**Reviewer output schema (JSON):** `verdict`, `meets_criteria` (boolean), `holdout_metrics` (only when evaluated), `findings` (each with severity and evidence), `change_requests` (specific and actionable, such as "switch to group split on customer\_id" or "add class weights"), and `summary_for_user`.

**Reviewer inputs from the Benchmarker:** the Reviewer receives a `benchmark_report` and `lessons` from the Benchmarker, and must fold the lessons into its checklist. Before returning `APPROVED`, the Reviewer must confirm the Benchmarker has run on the current iteration.

## 6b. Agent 4: Benchmarker (Kaggle validator and Reviewer coach)

**Role:** Independent auditor. It checks the Reviewer's work against what strong human practitioners did on the same problem, and it improves the Reviewer over time. It never trains the final model and never changes the plan directly.

**Step 1, fetch reference material.** Using the Kaggle API (`kaggle datasets download`, `kaggle kernels list`, `kaggle kernels pull`), download the dataset and the top-voted public notebooks for it. Credentials come from `~/.kaggle/kaggle.json` or the `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables, never hardcoded. Respect Kaggle's terms: store notebooks locally for analysis only, record the author and URL of each, and never republish their code.

**Step 2, extract what the winners did.** For each reference notebook, parse and record: the split strategy, the feature engineering steps, the models and ensembles used, the hyperparameters, the validation scheme, the final metric on the leaderboard or in the notebook, and any leakage or data-quality tricks. Store this in a structured `kaggle_knowledge_base.json`, keyed by dataset and problem type.

**Step 3, compare.** Compare the team's final result against the reference range, producing: the percentile of the team's score against the notebooks, which techniques top notebooks used that the team did not, which techniques the team used that no top notebook did, and whether the team's split matches the consensus.

**Step 4, audit the Reviewer.** Check whether the Reviewer's verdict was sound. Flag false approvals (approved, but a known technique would clearly beat it) and false rejections (rejected for a gap that top notebooks also have).

**Step 5, coach the Reviewer.** Convert each gap into a reusable **lesson**: a short rule with evidence, such as "On imbalanced tabular churn data, top notebooks use stratified K-fold plus class weights; check for it." Lessons are appended to a persistent `reviewer_lessons.json` and loaded into the Reviewer's checklist on every future run. Deduplicate lessons, and require each to cite at least two reference notebooks before it is promoted to a standing rule.

**Benchmarker output schema (JSON):** `reference_notebooks` (title, author, URL, score), `reference_score_range`, `team_percentile`, `techniques_missed`, `techniques_unique_to_team`, `reviewer_audit` (false\_approval, false\_rejection, notes), `lessons` (rule, evidence, confidence), and `recommended_changes_for_planner`.

**Do not game the benchmark.** The Benchmarker compares and teaches. It must never copy a notebook's code into the Worker, and must never use leaderboard test labels. The goal is better judgment, not copied solutions.

## 7. Loop control and termination

- Stop on `APPROVED`.
- Stop at `max_iterations` or the time budget, and publish the best result so far, clearly labeled as not meeting criteria.
- Stop early if two consecutive iterations show no improvement beyond a small epsilon.
- **The holdout set is evaluated at most once per approval attempt**, to prevent the loop from overfitting to it.
- Log every iteration: plan, results, verdict, and the diff between plans.

## 8. Final published output

When the loop ends, generate a `report.md` containing: problem framing, data profile summary, final split strategy and why, feature engineering applied, comparison table of all models across iterations, final model with holdout metrics, feature importances, limitations and risks, and instructions to reload and use the saved model. Also save the final model, pipeline, and a `run_history.json`.

## 9. Tech stack

- Python 3.11+, pandas, numpy, scikit-learn, PyTorch (for the neural network option), Optuna, matplotlib.
- Pydantic for all agent contracts.
- LangGraph for orchestration.
- LLM access abstracted behind a single `llm_client` interface, so it can switch from a local or API model to Databricks Foundation Model APIs later without touching agent logic.
- Tracking abstracted behind a `tracker` interface: MLflow locally with a file store, which maps directly to Databricks-managed MLflow later.

## 10. Project structure

- `agents/` with `planner.py`, `worker.py`, `reviewer.py`
- `schemas/` with Pydantic models for each message
- `tools/` with `profile_dataset.py`, `split.py`, `features.py`, `models.py`, `evaluate.py`, `sandbox.py`
- `graph.py` for the orchestration loop
- `config.yaml` for iteration caps, seeds, holdout fraction, and model list
- `main.py` as a CLI entry point: `python main.py --data file.csv --target y --goal "..." --metric f1 --threshold 0.85`
- `tests/` with unit tests and one end-to-end run on a small public dataset
- `README.md`

Add to the structure above: `agents/benchmarker.py`, `benchmarks/` (dataset suite, runner, scorecard), `knowledge/kaggle_knowledge_base.json`, and `knowledge/reviewer_lessons.json`.

## 11. Databricks migration notes

Design now so the move is a config change, not a rewrite:

- Replace local file paths with a `DataSource` interface, with Delta table and Unity Catalog implementations later.
- Swap the local LLM client for Databricks Model Serving or Foundation Model APIs.
- MLflow tracking and the model registry are already compatible. Register the approved model in Unity Catalog.
- Run the Worker's training as a Databricks job or notebook task, and use Spark or pandas-on-Spark for datasets too large for memory.
- Package the graph as a Databricks job or Asset Bundle.

## 12. Guardrails and rules for the build

- Never let any agent see holdout labels except the Reviewer's evaluation tool.
- Never fit transformers on validation or holdout data.
- Never silently drop rows; log every drop with a count.
- Every agent message must validate against its schema; on failure, retry up to two times with the validation error fed back.
- Set seeds everywhere and log them.
- Unsupervised path: skip accuracy, use silhouette and Davies-Bouldin, choose k via elbow and silhouette sweep, and have the Reviewer judge cluster stability and interpretability.
- Build incrementally: first the schemas and tools with tests, then each agent in isolation, then the graph, then the end-to-end run.

## 12b. Kaggle evaluation harness

Build a separate `benchmarks/` module that measures how good the whole system is, independent of any single run.

- **Dataset suite:** download 5 to 10 popular Kaggle datasets covering each problem type. Suggested starting set: Titanic (binary classification), House Prices (regression), Telco Customer Churn (imbalanced classification), Credit Card Fraud (extreme imbalance), Mall Customers (clustering), and a time-based set such as Store Sales.
- **Run protocol:** run the full four-agent loop on each dataset with identical settings, then record the final holdout score, iterations used, runtime, and cost.
- **Scorecard:** for each dataset, compare against the median and top-quartile score of the reference notebooks, and report the percentile. Save it as `benchmark_scorecard.md`.
- **Improvement loop:** after each full suite run, review which lessons the Benchmarker created, re-run the suite with the updated `reviewer_lessons.json`, and record whether scores improved. Keep a versioned history so gains are measurable and regressions are caught.
- **Targets:** reach the median of reference notebooks on every dataset, and the top quartile on at least half, within the same iteration cap.
- **Honesty rule:** report datasets where the system underperforms. Do not cherry-pick.

## 13. Acceptance test

Run the full system on a public dataset such as Telco Churn or California Housing. It must: pick the correct problem type, justify the split strategy, run at least three model families plus a baseline, loop at least once on a Reviewer change request, evaluate the holdout exactly once at approval, and emit `report.md`.

The Benchmarker must additionally download at least three reference notebooks, produce a `benchmark_report`, and add at least one new lesson to `reviewer_lessons.json`. The Reviewer must then demonstrably use that lesson on the next run.
