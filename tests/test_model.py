from types import SimpleNamespace

import optuna
import pandas as pd
import pytest

from churnlens.data import TARGET
from churnlens.model import (
    _pruning_callback,
    baseline_pipeline,
    features_and_label,
    score,
    split_customers,
    tune_lightgbm,
)


def test_split_keeps_churn_rate_and_sizes(customers: pd.DataFrame) -> None:
    split = split_customers(customers)

    sizes = [len(split.train), len(split.valid), len(split.test)]
    assert sum(sizes) == len(customers)
    assert sizes == pytest.approx([4225, 1409, 1409], abs=1)
    for part in (split.train, split.valid, split.test):
        assert part[TARGET].mean() == pytest.approx(customers[TARGET].mean(), abs=0.005)


def test_baseline_beats_random_ranking(customers: pd.DataFrame) -> None:
    split = split_customers(customers)
    model = baseline_pipeline().fit(*features_and_label(split.train))

    scores = score(model, split.valid)

    # A random ranking scores PR-AUC equal to the churn rate.
    assert scores.pr_auc > scores.churn_rate + 0.25
    assert 0 < scores.brier < 0.25


def test_pipeline_ignores_unseen_category(customers: pd.DataFrame) -> None:
    split = split_customers(customers)
    model = baseline_pipeline().fit(*features_and_label(split.train))
    features, _ = features_and_label(split.test.head(1))
    features.loc[features.index[0], "contract"] = "Three year"

    assert model.predict_proba(features).shape == (1, 2)


def test_tuning_refits_with_early_stopped_tree_count(customers: pd.DataFrame) -> None:
    split = split_customers(customers)

    tuned = tune_lightgbm(split, n_trials=3)

    assert tuned.trials_completed + tuned.trials_pruned == 3
    assert tuned.params["n_estimators"] < 2000
    assert (
        len(tuned.pipeline.named_steps["model"].booster_.dump_model()["tree_info"])
        == (tuned.params["n_estimators"])
    )
    assert score(tuned.pipeline, split.test).pr_auc > 0.5


def _env(iteration: int, value: float) -> SimpleNamespace:
    return SimpleNamespace(
        iteration=iteration,
        evaluation_result_list=[("valid_0", "average_precision", value, True)],
    )


def test_pruning_callback_stops_a_trial_below_the_median() -> None:
    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=1, n_warmup_steps=0),
    )
    first = study.ask()
    _pruning_callback(first)(_env(0, 0.9))
    study.tell(first, 0.9)

    second = study.ask()
    callback = _pruning_callback(second)
    callback(_env(1, 0.1))  # off-cycle iterations are not reported
    with pytest.raises(optuna.TrialPruned):
        callback(_env(0, 0.1))
