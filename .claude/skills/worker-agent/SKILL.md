---
name: worker-agent
description: Role, rules and artifacts of the Worker agent (agents/worker.py, tools/train_job.py). Use when changing training, preprocessing, hyperparameter search, the sandbox, or what the Worker saves each iteration.
---

# Worker (agents/worker.py + tools/train_job.py)

Execution engineer. Follows the plan exactly and does not improvise strategy.

## Responsibilities
- Split the `dev` frame (holdout already removed) exactly as planned, fixed seed.
- Preprocess with sklearn `Pipeline` + `ColumnTransformer`, **fit on training data only**.
- Train every model in the plan **plus a baseline**; random search with CV on the train set (CV type follows the split: stratified, group, time series).
- Record validation metrics, train metrics, CV mean/std, train time, feature importances, confusion matrix and Brier score (classification) or residual diagnostics (regression); clustering sweeps k and records silhouette, Davies-Bouldin and bootstrap stability (ARI).
- Run in a **sandboxed subprocess with a timeout**; return errors instead of crashing.
- Log every dropped row with a count.

## Hard rules
- Never receives the holdout, `HoldoutVault`, or `kaggle_tools`, so it cannot copy solutions.
- Never fit transformers on validation or holdout data. Seeds everywhere.
- Output is `WorkerOutput`.

## Artifacts per iteration (`iter_N/worker/`)
`results.json`, `model_comparison.csv`, `changes.md` (each model's score change versus the previous iteration, new models, whether tuned params changed), `code/` (exact code executed), `artifacts/*.joblib` (fitted pipelines), `job.json`, `stdout.log`, `stderr.log`. Row-level pickles are deleted after training.
