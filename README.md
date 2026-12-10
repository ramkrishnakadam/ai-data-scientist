# Four-Agent AI Data Scientist

An autonomous pipeline for machine learning on tables. You give it a dataset (a local CSV or Parquet file, a Kaggle dataset, or just a topic to search Kaggle for) and a goal, such as *"predict churn, F1 ≥ 0.8"*. Four agents then plan the experiment, train and tune models, review the work against a sealed holdout set, and compare it with public Kaggle notebooks. They repeat this until the result is approved or a stop condition is reached.

Each run gives you:
- a trained **scikit-learn pipeline** you can load and use straight away,
- a **report** explaining the data, the decisions taken and the results,
- an executed **Jupyter notebook** for each iteration (EDA, models, tuning, insights).

## How the agents work together

```mermaid
flowchart LR
    U([Goal + data]) --> P[Planner] --> W[Worker] --> R1[Reviewer<br/>pre-review] --> C[LLM critic<br/>optional] --> B[Benchmarker] --> R2{Reviewer<br/>verdict}
    R2 -- revise --> P
    R2 -- approved --> OUT([Model + report])
```

Only the Reviewer touches the sealed holdout, and only the Planner and Benchmarker call Kaggle. The loop stops on approval, after the maximum number of iterations, after two iterations without improvement, or when the time budget runs out.

| Agent | Reads | Produces | Must not |
|---|---|---|---|
| **Planner** ([agents/planner.py](agents/planner.py)) | goal, data profile, Kaggle search, Reviewer change requests | plan: target, split, feature treatment, models | train models |
| **Worker** ([agents/worker.py](agents/worker.py), [tools/train_job.py](tools/train_job.py)) | plan + development data only | fitted pipelines, cross-validated metrics, code for each iteration | see the holdout or Kaggle |
| **Reviewer** ([agents/reviewer.py](agents/reviewer.py)) | Worker results, benchmark, standing lessons, holdout (once) | verdict `APPROVED` / `REVISE` / `FAILED` + change requests | evaluate the holdout twice in one iteration |
| **Benchmarker** ([agents/benchmarker.py](agents/benchmarker.py)) | public Kaggle notebooks for the dataset | technique tags, reference scores, lessons, an audit of the Reviewer | copy notebook code |
| **LLM critic** ([agents/critic.py](agents/critic.py), optional) | summaries of the data, plan, results and rule findings | advisory concerns and suggestions | approve, block, or see the holdout |

## How to use it

### Step 1: Check prerequisites
- **Python 3** (tested with 3.14) and **git**.
- *Optional:* a free [Kaggle](https://www.kaggle.com) account, to download Kaggle datasets and benchmark against Kaggle notebooks.
- *Optional:* [Claude Code](https://claude.com/claude-code) (the CLI or the VS Code extension) or an Anthropic API key, to turn on the LLM critic.

### Step 2: Clone and install
```bash
git clone https://github.com/ramkrishnakadam/ai-data-scientist.git
cd ai-data-scientist
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
On Windows, use `.venv\Scripts\pip` and `.venv\Scripts\python` instead of `.venv/bin/...`.

### Step 3: Try it on the bundled sample data
No accounts are needed for this step.
```bash
.venv/bin/python main.py --data data/synth_churn.csv --target churn \
  --goal "predict churn" --metric f1 --threshold 0.75
```
You'll see each agent report as it works. The last line names the run's `report.md`. The exit code is `0` when the model is approved and `2` when it isn't.

### Step 4 (optional): Connect Kaggle
1. On Kaggle, go to **Settings → API → Create New Token**. This downloads `kaggle.json`.
2. Move it into place:
   ```bash
   mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   ```
   Alternatively, export `KAGGLE_USERNAME` and `KAGGLE_KEY`, or `KAGGLE_API_TOKEN`.
3. Check that it works: `.venv/bin/kaggle datasets list -s titanic`
4. Competition datasets need their rules accepted on the Kaggle website first. If they haven't been, the tool tells you which page to visit.

### Step 5 (optional): Turn on the LLM critic
The agents work without an LLM. With one, an extra reviewer comments on each iteration. For example, it can point out that a missed cancer diagnosis costs more than a false alarm, or cancel a rule-based request that doesn't fit the data. Choose either option:
- **Claude Code, no API key needed:** if Claude Code is installed and you're logged in, there's nothing to do. The pipeline finds the `claude` CLI on your PATH, or inside the VS Code extension, and uses your Claude login. These calls count against your Claude plan's usage limits.
- **Anthropic API:** `.venv/bin/pip install anthropic`, then `export ANTHROPIC_API_KEY=...`

The first line of every run tells you which one is in use, for example `[critic] LLM critic on (ClaudeCodeLLM, sonnet)`. Add `--llm none` to any run to switch it off.

### Step 6: Train on your own data
Choose one data source:
```bash
# A local CSV or Parquet file
.venv/bin/python main.py --data path/to/my.csv --target my_label_column \
  --goal "predict my_label_column" --metric f1 --threshold 0.8

# A Kaggle dataset, by its slug (the owner/name part of the dataset URL)
.venv/bin/python main.py --kaggle uciml/breast-cancer-wisconsin-data --target diagnosis \
  --goal "predict whether a tumor is malignant or benign" --metric f1 --threshold 0.95

# A topic: the Planner searches Kaggle and picks the most-voted matching dataset
.venv/bin/python main.py --kaggle "titanic survival" --goal "predict survival" --metric accuracy --threshold 0.8

# Local data, compared against notebooks for a related Kaggle dataset
.venv/bin/python main.py --data my.csv --target y --goal "..." --benchmark-slug owner/dataset
```
Tips:
- **Pick a reachable threshold.** If the holdout can't reach it, the run ends as not approved (`FAILED_MAX_ITERATIONS`). That's the intended, honest result, not a crash.
- **Leave out `--target` and `--metric`** to let the Planner choose. Naming the target is safer.
- **The problem type is detected automatically.** Classification, regression, time-series forecasting and clustering are all supported.

### Step 7: Read the results
Everything is written to `runs/<project>_<timestamp>/`:

| File | What's in it |
|---|---|
| `report.md` | Start here: data profile, split, features, every model's scores, holdout result, benchmark, LLM critic notes, limitations |
| `iter_N/iteration_N_notebook.ipynb` | An executed notebook for iteration N: EDA, models, tuning, model selection, insights |
| `CHANGELOG.md` | What each agent did in each iteration |
| `final/model_pipeline.joblib` | The approved model, including all preprocessing |
| `iter_N/{planner,worker,reviewer,benchmarker}/` | Each agent's outputs; the Worker's training code is in `iter_N/worker/code/` |
| `holdout_evaluations.jsonl` | Every holdout evaluation (at most one per iteration) |

To rebuild the notebooks for an earlier run: `.venv/bin/python make_notebook.py runs/<run-folder>`

### Step 8: Use the trained model
The saved pipeline contains all the preprocessing, so you pass it the raw columns:
```python
import joblib, pandas as pd

pipe = joblib.load("runs/<run-folder>/final/model_pipeline.joblib")
new_data = pd.read_csv("new_data.csv")   # same columns as the training data, without the target
predictions = pipe.predict(new_data)
probabilities = pipe.predict_proba(new_data)   # classification only
```
The "Reload and use" section of `report.md` lists the exact columns the model expects.

## Command-line options

| Option | Meaning |
|---|---|
| `--data PATH` | Local CSV or Parquet file |
| `--kaggle SLUG_OR_TOPIC` | Kaggle dataset slug (`owner/name`) or plain-English topic |
| `--target COLUMN` | Column to predict (otherwise the Planner infers it) |
| `--goal TEXT` | **Required.** What you want, in plain words |
| `--metric NAME` | e.g. `f1`, `accuracy`, `roc_auc`, `recall`, `r2`, `rmse` |
| `--threshold X` | Score the holdout must reach for approval |
| `--max-iterations N` | Maximum number of loop iterations (default 5) |
| `--time-budget MIN` | Stop after this many minutes |
| `--llm auto\|claude_code\|anthropic\|none` | LLM backend (default `auto`) |
| `--benchmark-slug SLUG` | Kaggle dataset to benchmark against when using `--data` |
| `--project-name NAME` | Name used for the run folder |
| `--business-context TEXT_OR_MD_FILE` | Fills the notebook's Problem Statement |
| `--data-dictionary MD_FILE` | Column descriptions shown in the notebook |
| `--config PATH` | Another config file (default `config.yaml`) |

Other settings are in [config.yaml](config.yaml): holdout size, number of cross-validation folds, random-search draws, seed, `llm_backend`, `llm_model` and `llm_critic`.

## Run the tests
```bash
.venv/bin/python -m pytest -q tests
```
The tests use a fake Kaggle and a fake LLM, so they need no network access, no accounts and no API key.

## Design notes
- **Holdout isolation:** the holdout is carved once in [graph.py](graph.py), and the Worker only receives the development data. `HoldoutVault` is used only by the Reviewer and refuses a second evaluation in the same iteration.
- **Kaggle isolation:** only the Planner and Benchmarker get Kaggle access. The Benchmarker stores technique tags, scores, author and URL, never notebook code.
- **Lessons loop:** the Benchmarker writes `knowledge/reviewer_lessons.json`. A lesson becomes "standing" once at least 2 notebooks support it. The Reviewer loads standing lessons on every run and raises change requests that block approval until the Planner adopts the technique.
- **LLM critic guardrails,** enforced in code:
  - Its concerns are capped at `warning`, so it can never block approval.
  - It never touches the verdict, so it can never approve.
  - It may only suggest actions the Planner supports.
  - It may cancel only rule-based requests that don't fit the data. It can never cancel leakage or split fixes, lesson or Benchmarker requests, or anything while a critical finding is open.

  Every prompt, reply and guardrail decision is saved to `iter_N/reviewer/llm_critique.json`. Treat its comments as a second opinion to check, not as exact figures.
- **Without an LLM, runs are deterministic.** The same data, config and seed give the same plan and the same models.
- **Databricks path:** `DataSource` and `Tracker` are interfaces, and [tools/train_job.py](tools/train_job.py) is a self-contained job entry point.
- **Not built yet:** a LangGraph wrapper, a PyTorch MLP (scikit-learn's MLP is used), Optuna (random search is used), and the `benchmarks/` suite runner. MLflow is used only if it's installed.
- **Claude Code users:** `.claude/skills/` contains project skills that describe each agent and how to run the pipeline.
