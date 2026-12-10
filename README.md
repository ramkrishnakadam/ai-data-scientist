# Four-Agent AI Data Scientist

An autonomous tabular-ML pipeline. Give it a dataset (a local CSV/Parquet file, a Kaggle slug, or just a topic) and a goal such as *"predict churn, F1 ≥ 0.8"*. Four cooperating agents then plan the experiment, train and tune models, review the work against a sealed holdout, and benchmark it against public Kaggle notebooks. They iterate until the result is approved or a stop condition is reached. Every iteration produces an executed Jupyter notebook, and the approved model is saved as a reusable scikit-learn pipeline.

Planner -> Worker -> Reviewer -> Benchmarker -> Reviewer (final verdict) -> publish or back to Planner.

## How the agents work together

```mermaid
flowchart TD
    U([User goal<br/>dataset · target · metric · threshold]) --> P

    subgraph LOOP["Iteration loop (graph.py)"]
        direction TB
        P["🧭 Planner<br/>profile data · choose split,<br/>features, models"]
        W["🛠️ Worker<br/>train + tune models<br/>in a sandbox (dev data only)"]
        R1["🔍 Reviewer: pre-review<br/>leakage, baseline, tuning,<br/>standing lessons"]
        B["📊 Benchmarker<br/>compare to public Kaggle notebooks<br/>write lessons"]
        R2{"⚖️ Reviewer: final verdict<br/>one holdout evaluation"}
        P -->|plan| W
        W -->|models + metrics| R1
        R1 -->|pre-review| B
        B -->|benchmark| R2
        R2 -->|REVISE: change requests| P
    end

    R2 -->|APPROVED| PUB[["📦 Publish<br/>final/model_pipeline.joblib<br/>report.md · notebooks"]]
    R2 -->|"max iterations / 2 stalls /<br/>time budget"| F[["⛔ Stop: not approved<br/>report best attempt"]]

    K[(Kaggle API)] -.-> P
    K -.-> B
    H[(🔒 HoldoutVault<br/>carved once)] -.->|Reviewer only| R2
    L[(knowledge/<br/>reviewer_lessons.json)] -.->|standing lessons| R1
    B -.->|new lessons| L
```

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
- **LLM:** optional. Agents are deterministic; set `ANTHROPIC_API_KEY` to have an LLM polish rationale/summary text (`llm_client.py`; add a Databricks subclass later).
- **Databricks path:** `DataSource` and `Tracker` interfaces, sandboxed `tools/train_job.py` is a self-contained job entry point.
- **Not built (yet):** LangGraph wrapper, PyTorch MLP (sklearn MLP is used), Optuna (random search is used), MLflow is used only if installed. `benchmarks/` suite runner not implemented.
