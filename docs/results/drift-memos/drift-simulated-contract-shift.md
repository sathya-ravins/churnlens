# Churn model drift memo, week of simulated-contract-shift

**1 of 19 inputs shifted this week. Recommendation: watch.**

This week's 1,409 customers were compared with the 5,634 customers the model was trained on.

The largest shifts: contract: share of "Month-to-month" rose from 55.0% to 73.7%.

Predicted churn is stable: the average predicted probability is 27.3% against 26.6% at training time.

Outcomes are known for these customers: PR-AUC is 0.677 against 0.668 on held-out customers at training time (+0.009).

Watch. Some inputs moved but the model's predictions did not. Note the columns below and check whether the move continues next week.

| Column | What changed | Drift score | Threshold |
|---|---|---:|---:|
| contract | share of "Month-to-month" rose from 55.0% to 73.7% | 0.139 | 0.100 |
