# Churn model drift memo, week of simulated-stable

**No input moved beyond its threshold this week. Recommendation: no action.**

This week's 1,409 customers were compared with the 5,634 customers the model was trained on.

Predicted churn is stable: the average predicted probability is 26.2% against 26.6% at training time.

Outcomes are known for these customers: PR-AUC is 0.686 against 0.668 on held-out customers at training time (+0.018).

No action needed. Keep the current model and check again next week.
