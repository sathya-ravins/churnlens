"""Train both models, track them in MLflow and register the better one as champion.

Selection uses validation PR-AUC from models fitted on the training split only. The
test split is scored once per model for the report and plays no part in the choice.

    python -m churnlens.train --trials 40
"""

import argparse
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.pipeline import Pipeline

from churnlens.data import DEFAULT_RAW_PATH, ID_COLUMN, TARGET, load_customers
from churnlens.model import (
    SEED,
    Split,
    baseline_pipeline,
    features_and_label,
    score,
    split_customers,
    tune_lightgbm,
)

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "churnlens"
MODEL_NAME = "churnlens"
CHAMPION = "champion"
REFERENCE_ARTIFACT = "reference/customers.parquet"

# MLflow saves sklearn models with skops, which refuses to load any type not listed.
# These are the ones our two pipelines contain beyond scikit-learn's own classes:
# OneHotEncoder's output dtype and the LightGBM estimator with its booster.
SKOPS_TRUSTED_TYPES = [
    "numpy.dtype",
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
]


@dataclass(frozen=True)
class CandidateResult:
    name: str
    run_id: str
    model_uri: str
    valid_pr_auc: float
    test: dict[str, float]


@dataclass(frozen=True)
class TrainingReport:
    trained_at: str
    rows: int
    champion: str
    champion_version: str
    candidates: list[CandidateResult]


def _log_model(pipeline: Pipeline, sample: pd.DataFrame) -> str:
    """Log the pipeline and return its model URI, which is what the registry takes."""
    features, _ = features_and_label(sample)
    signature = infer_signature(features, pipeline.predict_proba(features)[:, 1])
    info = mlflow.sklearn.log_model(
        pipeline,
        name="model",
        signature=signature,
        input_example=features.head(3),
        # predict_proba is what serving calls; predict would return hard 0/1 labels.
        pyfunc_predict_fn="predict_proba",
        skops_trusted_types=SKOPS_TRUSTED_TYPES,
    )
    return str(info.model_uri)


def _log_reference(frame: pd.DataFrame) -> None:
    """Store the rows the model was fitted on, so drift is measured against them."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / Path(REFERENCE_ARTIFACT).name
        frame.drop(columns=[ID_COLUMN]).to_parquet(path, index=False)
        mlflow.log_artifact(str(path), artifact_path=str(Path(REFERENCE_ARTIFACT).parent))


def _train_baseline(split: Split, fit_rows: pd.DataFrame) -> CandidateResult:
    with mlflow.start_run(run_name="logistic-baseline") as run:
        on_train = baseline_pipeline().fit(*features_and_label(split.train))
        valid_pr_auc = score(on_train, split.valid).pr_auc
        final = baseline_pipeline().fit(*features_and_label(fit_rows))
        test = score(final, split.test).as_dict()
        mlflow.log_params({"model": "logistic_regression", "max_iter": 1000})
        mlflow.log_metric("valid_pr_auc", valid_pr_auc)
        mlflow.log_metrics({f"test_{key}": value for key, value in test.items()})
        model_uri = _log_model(final, split.test)
        _log_reference(fit_rows)
    return CandidateResult("logistic-baseline", run.info.run_id, model_uri, valid_pr_auc, test)


def _train_lightgbm(split: Split, fit_rows: pd.DataFrame, n_trials: int) -> CandidateResult:
    with mlflow.start_run(run_name="lightgbm-optuna") as run:
        tuned = tune_lightgbm(split, n_trials=n_trials)
        test = score(tuned.pipeline, split.test).as_dict()
        mlflow.log_params({"model": "lightgbm", "optuna_trials": n_trials, **tuned.params})
        mlflow.log_metrics(
            {
                "valid_pr_auc": tuned.best_valid_pr_auc,
                "trials_completed": tuned.trials_completed,
                "trials_pruned": tuned.trials_pruned,
                **{f"test_{key}": value for key, value in test.items()},
            }
        )
        model_uri = _log_model(tuned.pipeline, split.test)
        _log_reference(fit_rows)
    return CandidateResult(
        "lightgbm-optuna", run.info.run_id, model_uri, tuned.best_valid_pr_auc, test
    )


def train_and_register(
    customers: pd.DataFrame,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    n_trials: int = 40,
    artifact_location: str | None = None,
) -> TrainingReport:
    """Train, log and register. artifact_location applies only when the experiment is new."""
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=artifact_location)
    mlflow.set_experiment(EXPERIMENT)
    split = split_customers(customers, seed=SEED)
    fit_rows = pd.concat([split.train, split.valid])

    candidates = [
        _train_baseline(split, fit_rows),
        _train_lightgbm(split, fit_rows, n_trials),
    ]
    winner = max(candidates, key=lambda candidate: candidate.valid_pr_auc)
    version = mlflow.register_model(winner.model_uri, MODEL_NAME)
    client = MlflowClient()
    client.set_registered_model_alias(MODEL_NAME, CHAMPION, version.version)
    client.set_model_version_tag(MODEL_NAME, version.version, "selected_by", "valid_pr_auc")

    return TrainingReport(
        trained_at=datetime.now(UTC).isoformat(timespec="seconds"),
        rows=len(customers),
        champion=winner.name,
        champion_version=str(version.version),
        candidates=candidates,
    )


def tracking_uri_from_env() -> str:
    """MLflow store for the service and the drift job.

    Locally this is the SQLite file. In AWS the store is RDS PostgreSQL, and the password
    arrives as its own variable from Secrets Manager, so the URI is assembled here rather
    than stored anywhere whole.
    """
    if explicit := os.environ.get("MLFLOW_TRACKING_URI"):
        return explicit
    host = os.environ.get("CHURNLENS_DB_HOST")
    if not host:
        return DEFAULT_TRACKING_URI
    user = quote(os.environ["CHURNLENS_DB_USER"], safe="")
    password = quote(os.environ["CHURNLENS_DB_PASSWORD"], safe="")
    database = os.environ.get("CHURNLENS_DB_NAME", "mlflow")
    return f"postgresql+psycopg://{user}:{password}@{host}:5432/{database}?sslmode=require"


def champion_uri() -> str:
    return f"models:/{MODEL_NAME}@{CHAMPION}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--report", type=Path, help="write the report as JSON here")
    args = parser.parse_args()

    customers = load_customers(args.data)
    report = train_and_register(customers, args.tracking_uri, args.trials)
    body = json.dumps(asdict(report), indent=2)
    print(body)
    if args.report:
        args.report.write_text(body + "\n")
    print(f"churn rate {customers[TARGET].mean():.3f}; champion is {champion_uri()}")


if __name__ == "__main__":
    main()
