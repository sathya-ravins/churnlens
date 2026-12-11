# Architecture

```mermaid
flowchart LR
    csv[(Telco CSV<br/>or weekly batch)] --> schema[pandera schema]
    schema --> train[train.py<br/>baseline + LightGBM/Optuna]
    train --> mlflow[(MLflow<br/>runs, registry,<br/>training rows)]
    mlflow -- champion alias --> api[FastAPI service]
    api --> book[Book page<br/>SHAP reasons]
    api --> planner[Planner<br/>OR-Tools knapsack]
    mlflow -- training rows,<br/>test PR-AUC --> drift[drift.py<br/>Evidently]
    schema --> drift
    drift --> memo[(Memo<br/>Markdown + JSON)]
    memo --> api
    train --> gate[gate.py<br/>CI floor check]
```

## Flow

1. `data.py` reads the CSV, renames columns once, and validates. A batch with the
   `Churn` column uses the labelled schema; scoring batches use the same schema minus
   the label.
2. `model.py` splits 60/20/20 (stratified). Both models are scikit-learn pipelines:
   one-hot encoding plus the estimator, so serving applies the exact preprocessing
   that was fitted.
3. `train.py` logs each candidate's parameters, metrics, fitted pipeline and training
   rows to MLflow, registers the better one by validation PR-AUC and moves the
   `champion` alias to it.
4. `serving.py` loads `models:/churnlens@champion`, scores the book once at start-up
   and answers API and page requests from memory. `explain.py` sums SHAP values of
   each one-hot group back to its source column.
5. `planner.py` turns probability and price into expected saving and offer cost and
   solves the budgeted selection.
6. `drift.py` loads the champion's training rows and test PR-AUC from MLflow, compares
   a new batch with Evidently, and writes the memo.
7. `gate.py` retrains into a temporary store in CI and fails the build when the
   champion falls below `eval/baseline.json`.

## Local vs AWS

| Piece | Local | AWS (infra/, not applied) |
|---|---|---|
| MLflow store | `sqlite:///mlflow.db` | RDS PostgreSQL 17, db.t4g.micro |
| Artifacts and book | `mlruns/`, `data/raw/` | S3 bucket, KMS, versioned |
| Service | `uvicorn` | App Runner, 1 vCPU / 2 GB, 1 to 2 instances |
| Drift job | `make drift` | not scheduled yet (known issue) |

The service reads `CHURNLENS_DB_*` variables and builds the PostgreSQL URI itself;
the password comes from the RDS-managed secret through App Runner's secret injection.
