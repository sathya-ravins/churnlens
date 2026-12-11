# Churn model drift memo, week of simulated-price-rise

**1 of 19 inputs shifted this week. Recommendation: watch.**

This week's 1,409 customers were compared with the 5,634 customers the model was trained on.

The largest shifts: monthly_charges: mean rose from 64.71 to 70.42 (+8.8%).

Predicted churn is stable: the average predicted probability is 26.8% against 26.6% at training time.

Outcomes are known for these customers: PR-AUC is 0.675 against 0.668 on held-out customers at training time (+0.008).

Watch. Some inputs moved but the model's predictions did not. Note the columns below and check whether the move continues next week.

| Column | What changed | Drift score | Threshold |
|---|---|---:|---:|
| monthly_charges | mean rose from 64.71 to 70.42 (+8.8%) | 0.202 | 0.100 |
