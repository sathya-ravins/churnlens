# Training results

Each file here is the JSON report written by `python -m churnlens.train --report ...`
on this Mac (Apple Silicon, 2 threads, efficiency cores). Dataset: IBM Telco Customer
Churn, 7,043 customers, 26.5% churned. Split 60/20/20, stratified, seed 20261211.

## 2026-12-11, 40 Optuna trials (13 pruned)

| Model | Valid PR-AUC | Test PR-AUC | Test ROC-AUC | Test Brier |
|-------|-------------:|------------:|-------------:|-----------:|
| Logistic regression | 0.652 | 0.650 | 0.843 | 0.137 |
| LightGBM (champion) | 0.680 | 0.668 | 0.842 | 0.137 |
| Random ranking | 0.265 | 0.265 | 0.500 | |

The whole run took about 60 seconds. The dataset is a small, synthetic sample published
by IBM for demos, so these numbers say little about a real telecom customer base.
