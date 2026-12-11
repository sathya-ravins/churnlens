"""Model definitions and evaluation.

Both models are scikit-learn pipelines that take the validated customer frame, so the
preprocessing used at serving time is the exact object fitted in training.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churnlens.data import CATEGORIES, NUMERIC_COLUMNS, TARGET

SEED = 20261211


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def split_customers(customers: pd.DataFrame, seed: int = SEED) -> Split:
    """60/20/20 split, stratified on the label so each part has the same churn rate."""
    train, rest = train_test_split(
        customers, test_size=0.4, stratify=customers[TARGET], random_state=seed
    )
    valid, test = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=seed)
    return Split(train=train, valid=valid, test=test)


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    # total_charges is missing only for customers in their first month, so 0 is the true value.
    numeric_steps: list[tuple[str, Any]] = [
        ("fill", SimpleImputer(strategy="constant", fill_value=0))
    ]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(
                    categories=list(CATEGORIES.values()),
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                list(CATEGORIES),
            ),
            ("num", Pipeline(numeric_steps), NUMERIC_COLUMNS),
        ],
        verbose_feature_names_out=False,
    )


def baseline_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def lightgbm_pipeline(params: dict[str, Any]) -> Pipeline:
    model = lgb.LGBMClassifier(random_state=SEED, n_jobs=2, verbose=-1, **params)
    return Pipeline([("prep", build_preprocessor(scale_numeric=False)), ("model", model)])


def features_and_label(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return frame.drop(columns=[TARGET]), frame[TARGET]


@dataclass(frozen=True)
class Scores:
    pr_auc: float
    roc_auc: float
    brier: float
    churn_rate: float

    def as_dict(self) -> dict[str, float]:
        return {
            "pr_auc": self.pr_auc,
            "roc_auc": self.roc_auc,
            "brier": self.brier,
            "churn_rate": self.churn_rate,
        }


def score(model: Pipeline, frame: pd.DataFrame) -> Scores:
    features, label = features_and_label(frame)
    churn_probability = model.predict_proba(features)[:, 1]
    return Scores(
        pr_auc=float(average_precision_score(label, churn_probability)),
        roc_auc=float(roc_auc_score(label, churn_probability)),
        brier=float(brier_score_loss(label, churn_probability)),
        churn_rate=float(np.mean(label)),
    )


def _suggest_params(trial: optuna.trial.BaseTrial) -> dict[str, Any]:
    return {
        "n_estimators": 2000,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 4, 64, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def _pruning_callback(trial: optuna.Trial, every: int = 25) -> Callable[[Any], None]:
    """Report validation PR-AUC to Optuna as trees are added, so poor trials stop early."""

    def callback(env: Any) -> None:
        if env.iteration % every:
            return
        for _dataset, metric, value, _higher_better in env.evaluation_result_list:
            if metric == "average_precision":
                trial.report(value, step=env.iteration)
                if trial.should_prune():
                    raise optuna.TrialPruned()

    return callback


@dataclass(frozen=True)
class TunedModel:
    pipeline: Pipeline
    params: dict[str, Any]
    best_valid_pr_auc: float
    trials_completed: int
    trials_pruned: int


def tune_lightgbm(split: Split, n_trials: int, seed: int = SEED) -> TunedModel:
    """Search LightGBM settings on the validation set, then refit on train + valid.

    The number of trees comes from early stopping on the validation set and is kept for
    the refit, so the final model never sees the test set during selection.
    """
    prep = build_preprocessor(scale_numeric=False)
    train_x, train_y = features_and_label(split.train)
    valid_x, valid_y = features_and_label(split.valid)
    train_matrix = prep.fit_transform(train_x)
    valid_matrix = prep.transform(valid_x)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial)
        model = lgb.LGBMClassifier(random_state=seed, n_jobs=2, verbose=-1, **params)
        model.fit(
            train_matrix,
            train_y,
            eval_X=(valid_matrix,),
            eval_y=(valid_y,),
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(100, verbose=False), _pruning_callback(trial)],
        )
        trial.set_user_attr("best_iteration", int(model.best_iteration_))
        valid_probability = np.asarray(
            model.predict_proba(valid_matrix, num_iteration=model.best_iteration_)
        )
        return float(average_precision_score(valid_y, valid_probability[:, 1]))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=50),
    )
    study.optimize(objective, n_trials=n_trials)

    best = study.best_trial
    params = _suggest_params(optuna.trial.FixedTrial(best.params))
    params["n_estimators"] = max(int(best.user_attrs["best_iteration"]), 1)
    pipeline = lightgbm_pipeline(params)
    pipeline.fit(*features_and_label(pd.concat([split.train, split.valid])))

    states = [trial.state for trial in study.trials]
    return TunedModel(
        pipeline=pipeline,
        params=params,
        best_valid_pr_auc=float(best.value) if best.value is not None else float("nan"),
        trials_completed=states.count(optuna.trial.TrialState.COMPLETE),
        trials_pruned=states.count(optuna.trial.TrialState.PRUNED),
    )
