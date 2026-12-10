# Four-Agent AI Data Scientist

An autonomous tabular-ML pipeline. Give it a dataset (a local CSV/Parquet file, a Kaggle slug, or just a topic) and a goal such as *"predict churn, F1 ≥ 0.8"*. Four cooperating agents then plan the experiment, train and tune models, review the work against a sealed holdout, and benchmark it against public Kaggle notebooks. They iterate until the result is approved or a stop condition is reached. Every iteration produces an executed Jupyter notebook, and the approved model is saved as a reusable scikit-learn pipeline.

## How the agents work together

```mermaid
flowchart LR
    U([Goal + data]) --> P[Planner] --> W[Worker] --> R1[Reviewer<br/>pre-review] --> C[LLM critic<br/>optional] --> B[Benchmarker] --> R2{Reviewer<br/>verdict}
    R2 -- revise --> P
    R2 -- approved --> OUT([Model + report])
```

Only the Reviewer touches the sealed holdout. Only the Planner and Benchmarker call Kaggle. The loop stops on approval, after max iterations, after two stalled iterations, or when the time budget runs out.

| Agent | Reads | Produces | Must not |
|---|---|---|---|
| **Planner** ([agents/planner.py](agents/planner.py)) | user goal, data profile, Kaggle search, reviewer change requests | `Plan`: target, split, feature actions, model list | train models |
| **Worker** ([agents/worker.py](agents/worker.py), [tools/train_job.py](tools/train_job.py)) | plan + **dev** frame only | fitted pipelines, CV metrics, per-iteration code | see the holdout or Kaggle |
| **Reviewer** ([agents/reviewer.py](agents/reviewer.py)) | worker results, benchmark, standing lessons, holdout (once) | verdict: `APPROVED` / `REVISE` / `FAILED` + change requests | evaluate the holdout twice in one iteration |
| **Benchmarker** ([agents/benchmarker.py](agents/benchmarker.py)) | public Kaggle notebooks for the dataset | technique tags, reference scores, lessons, an audit of the Reviewer | copy notebook code |

### One iteration, step by step

```mermaid
sequenceDiagram
    autonumber
    participant G as graph.py
    participant P as Planner
    participant W as Worker
    participant R as Reviewer
    participant B as Benchmarker
    participant V as HoldoutVault

    G->>P: goal + data (+ change requests from last iteration)
    P-->>G: Plan
    G->>V: carve holdout (first iteration, or when the split family changes)
    G->>W: Plan + dev frame
    W-->>G: model results
    G->>R: pre_review(plan, results)
    R-->>G: issues + lesson-based requests
    G->>B: run(plan, results, pre-review)
    B-->>G: benchmark + new lessons
    G->>R: final_review(..., benchmark, vault)
    R->>V: evaluate best model (once)
    V-->>R: holdout metrics
    R-->>G: APPROVED / REVISE / FAILED
    G->>G: write iteration artifacts + notebook
```

## Setup
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
Kaggle mode needs credentials: `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` + `KAGGLE_KEY` (or a `KAGGLE_API_TOKEN`).
For competition-style datasets, accept the rules on the Kaggle page first; the tool tells you which page.

## Run
```
.venv/bin/python main.py --data data/synth_churn.csv --target churn --goal "predict churn" --metric f1 --threshold 0.8
.venv/bin/python main.py --kaggle blastchar/telco-customer-churn --goal "predict churn" --metric f1 --threshold 0.6
.venv/bin/python main.py --kaggle "titanic survival" --goal "predict survival" --metric accuracy --threshold 0.8   # topic: Planner searches
.venv/bin/python main.py --data my.csv --benchmark-slug owner/dataset ...   # local data, benchmark against a Kaggle dataset
```
Outputs land in `runs/<project>_<timestamp>/`: `report.md`, `run_history.json`, `final/model_pipeline.joblib`, per-iteration code and artifacts, `holdout_evaluations.jsonl`.

## Notebooks
Every iteration writes `iter_N/iteration_N_notebook.ipynb` in the structure of the template notebook (problem statement, EDA, models, tuning, selection, insights), executed, with observations computed from the results. Rebuild any run's notebooks with `python make_notebook.py runs/<run>`. Optional: `--business-context` and `--data-dictionary` fill the Problem Statement.

## Tests
`.venv/bin/python -m pytest -q tests`  (the Kaggle layer is faked; no network needed)

## Design notes
- **Holdout isolation:** carved once in `graph.py`; the Worker only receives the `dev` frame. `HoldoutVault` is used only by the Reviewer and refuses a second evaluation in the same iteration.
- **Kaggle isolation:** only Planner and Benchmarker receive `kaggle_tools`. The Benchmarker stores technique tags, scores, author and URL, never notebook code.
- **Lessons loop:** Benchmarker writes `knowledge/reviewer_lessons.json` (candidate -> standing at >=2 citing notebooks). The Reviewer loads standing lessons on every run and raises lesson-sourced change requests that block approval until the Planner adopts the technique.
- **LLM:** optional. Backends (`llm_backend` in `config.yaml`, or `--llm`): `auto` uses `ANTHROPIC_API_KEY` if set, otherwise the **Claude Code CLI with your Claude login (no API key needed)**, found on PATH, via `CLAUDE_CODE_BIN`, or inside the VS Code extension; `none` turns it off. Claude Code calls count against your Claude plan's usage limits. It polishes the rationale and summary text (`llm_client.py`), and runs the **LLM critic** ([agents/critic.py](agents/critic.py)), an advisory second opinion after the rule-based pre-review. The critic sees summaries only, never raw rows or the holdout. Code-enforced guardrails: its concerns are capped at `warning` so it can never block, it never touches the verdict so it can never approve, it may suggest only actions the Planner supports, and it may cancel only rule requests that don't fit the data (never leakage/split fixes, lesson or benchmarker requests, or anything while a critical finding is open). Every prompt, reply and guardrail decision is saved to `iter_N/reviewer/llm_critique.json` and summarised in the report. Turn it off with `llm_critic: false` in `config.yaml`.
- **Databricks path:** `DataSource` and `Tracker` interfaces, sandboxed `tools/train_job.py` is a self-contained job entry point.
- **Not built (yet):** LangGraph wrapper, PyTorch MLP (sklearn MLP is used), Optuna (random search is used), MLflow is used only if installed. `benchmarks/` suite runner not implemented.
