# Drift job results

The public dataset is a single snapshot, so there is no real "next week". Three
synthetic weeks were made from the 1,409 test customers with `tools/simulate_week.py`
(bootstrap resample, seed 20261211) and run through `python -m churnlens.drift` against
champion version 1 on 2026-12-11. The full memos are in [drift-memos/](drift-memos/).

| Scenario | Change applied | Inputs drifted | Mean P(churn) | PR-AUC | Memo action |
|---|---|---:|---:|---:|---|
| stable | none | 0 of 19 | 26.2% | 0.686 | no action |
| price-rise | fibre monthly charge +15% | 1 (monthly_charges, 0.202) | 26.8% | 0.675 | watch |
| contract-shift | 40% of 1- and 2-year contracts to month-to-month | 1 (contract, 0.139) | 27.3% | 0.677 | watch |

Training rows: 26.6% mean predicted churn. Champion test PR-AUC: 0.668. Drift scores are
Evidently's normed Wasserstein distance (numbers) and Jensen-Shannon distance
(categories), threshold 0.1.

## What this shows, and what it does not

- The stable week raises no alarm, and each injected change is the one column flagged,
  with a sentence that states the direction and size of the move.
- Moving 40% of fixed-term customers to month-to-month raised the mean predicted churn
  by only 0.7 points. The model still sees their long tenure and add-on services, which
  it has learned go with staying. In real data, customers who give up a contract
  would likely change in other ways too; the simulation changes one column only.
- The labels in the synthetic weeks are the original outcomes. So the PR-AUC column
  cannot show concept drift here; it only confirms the memo's label branch works.
- First version of this job compared each week's PR-AUC with PR-AUC on the training rows
  (0.742). That is in-sample and optimistic, so every labelled week looked like a 0.06
  drop and the memo said "retrain" even for the unchanged week. The reference is now the
  champion's test PR-AUC, logged in MLflow at training time.
