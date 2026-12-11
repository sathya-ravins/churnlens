# churnlens

A churn model that turns predictions into a contact list that fits a fixed retention budget, with weekly drift reports written in plain English.

**Status:** runs locally end to end; not deployed. The design, library choices and
build path are in [docs/study-guide.pdf](docs/study-guide.pdf) and
[docs/spec.yaml](docs/spec.yaml); how the pieces connect is in
[docs/architecture.md](docs/architecture.md).

The data is IBM's public Telco Customer Churn sample: 7,043 customers, one snapshot,
26.5% churned. It is small and synthetic, so the numbers below show the method works,
not what a real telecom would see.

## What it does

- **Validates** every input batch with a pandera schema: types, allowed categories,
  unique ids, and two rules on billing totals. Training and scoring share the schema.
- **Trains** a logistic regression baseline and a LightGBM model tuned by Optuna (with
  pruning), logs both to MLflow, and registers the one with the higher validation
  PR-AUC as `churnlens@champion`.
- **Serves** scores and SHAP reasons over FastAPI, with an HTMX terminal UI that
  ranks the customer book and explains any customer on Enter.
- **Plans** retention offers: expected saving and offer cost per customer, then an
  exact 0/1 knapsack (OR-Tools) picks who to contact within the budget. Downloadable
  as CSV.
- **Checks drift** weekly with Evidently and writes a memo from fixed templates: what
  moved, by how much, whether predictions moved, and one of four actions.
- **Gates CI** on the champion's test PR-AUC and Brier score against
  `eval/baseline.json`.

## Running locally

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). Everything runs on the laptop;
MLflow uses a SQLite file and a local `mlruns/` folder.

```bash
uv sync
make data        # downloads the 970 KB CSV and checks its SHA-256
make lint
make test
```

Train and register a champion (about a minute on 2 threads), then start the service:

```bash
make train
```

```bash
make serve       # http://127.0.0.1:8000 (book), /planner, /drift, /api/docs
```

Write a drift memo for a synthetic week (the dataset has no real weeks):

```bash
PYTHONPATH=src uv run python tools/simulate_week.py price-rise data/current/price-rise.csv
```

```bash
make drift WEEK=data/current/price-rise.csv
```

Keys in the UI: `j`/`k` move between rows, `Enter` explains the row, `/` jumps to the
filters, `b`, `p`, `d` switch pages.

## Results so far

All from local runs on 2026-12-11.

- Test PR-AUC 0.668 for LightGBM against 0.650 for the logistic baseline and 0.265 for
  a random ranking. ROC-AUC is the same for both (0.842 vs 0.843).
  [docs/results/training.md](docs/results/training.md)
- The CI gate retrains with 20 trials on GitHub's Linux runner and gets the same test
  PR-AUC (0.6666) as the Mac.
- Knapsack against "highest risk first" on the 1,409 test customers: never worse,
  0 to 7% more expected net saving with the default offer terms, every solve proven
  optimal in under 0.03 s. The gain is small because risk and price move together in
  this data. [docs/results/planner.md](docs/results/planner.md)
- Drift memos for three synthetic weeks: the unchanged week raises nothing, and a 15%
  fibre price rise and a contract shift are each flagged on the right column.
  [docs/results/drift.md](docs/results/drift.md)
- 66 tests, 92% line coverage.

## Known issues

- The offer terms in the planner (save rate 30%, 20% discount for 3 months) are
  assumptions. Nothing here measures how many customers an offer keeps; that needs an
  A/B test.
- The drift weeks are synthetic and keep the original labels, so concept drift is not
  really tested.
- The drift job is not scheduled in AWS yet: Terraform covers the service, but not an
  ECS task on a weekly EventBridge schedule, and memos are read from a local folder.
- No screenshots: the unattended build could not start a browser preview. The pages
  are covered by tests and the colours were checked against WCAG AA by calculation.
- First version of the drift memo compared live PR-AUC with in-sample training PR-AUC
  and told every labelled week to retrain. Fixed; see docs/results/drift.md.

## Deploying

Nothing is deployed; it needs an AWS account. `infra/` holds the AWS stack: App Runner
for the service, RDS PostgreSQL for MLflow's tracking and registry store, a
KMS-encrypted S3 bucket for models and the customer book, ECR, and a budget alert
([ADR 0003](docs/decisions/0003-app-runner-and-rds-for-mlflow.md)). Terraform is only
validated in CI.

```bash
cd infra && cp terraform.tfvars.example terraform.tfvars   # VPC, subnets, route tables, image tag, email
terraform init && terraform plan
```

The order is: apply with `-target=aws_ecr_repository.app`, push the image, apply the
rest, then train once with `MLFLOW_TRACKING_URI` pointing at the RDS store and the
experiment's artifact location in the bucket, and upload the customer book to
`s3://<bucket>/book/customers.csv`. `terraform destroy` removes it all; in `dev` the
bucket and registry are force-deleted and the database skips its final snapshot.

## What I learned

### Technical

### Design decisions I'd revisit

### What surprised me
