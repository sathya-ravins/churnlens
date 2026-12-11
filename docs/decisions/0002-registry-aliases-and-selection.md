# 0002. Champion chosen on validation PR-AUC and marked with a registry alias

Date: 2026-12-11. Status: accepted.

## Context

The spec says "a registry with stages". MLflow 3 deprecated stages (Staging,
Production) in favour of aliases on model versions. Two candidates are trained per run:
a logistic regression baseline and a LightGBM model tuned with Optuna.

About 27% of customers churn. Accuracy rewards a model that predicts "stays" for
everyone (73%), so it says little about how well the model ranks the customers worth
contacting. PR-AUC measures that ranking on the minority class; a random ranking scores
the churn rate.

## Decision

- Both candidates are fitted on the training split, scored on the validation split,
  and the higher validation PR-AUC wins. Each is then refitted on train + validation.
  The test split is scored once per candidate for the report and never used to choose.
- The winner is registered as a new version of `churnlens` and given the alias
  `champion`. Serving loads `models:/churnlens@champion`, so promoting or rolling back
  is one alias change and needs no redeploy.
- No class reweighting. The retention planner multiplies probabilities by money, so
  they need to stay calibrated; reweighting would inflate them. The Brier score is
  logged next to PR-AUC to keep an eye on this.
- pandas is held below 3.0 because Evidently 0.7.23 imports a pandas internal that
  3.0 removed.

## Consequences

- On this dataset LightGBM wins by about 0.03 validation PR-AUC and 0.018 test PR-AUC,
  with the same ROC-AUC and a slightly worse Brier score (docs/results). The gap is
  small; the baseline stays in every run as the reference the CI gate compares to.
- MLflow saves scikit-learn models with skops, which only loads listed types. The
  LightGBM classes are added to the trusted list in train.py.
