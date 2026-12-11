import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient

from churnlens.data import ID_COLUMN, TARGET
from churnlens.train import (
    CHAMPION,
    MODEL_NAME,
    REFERENCE_ARTIFACT,
    TrainingReport,
    champion_uri,
    tracking_uri_from_env,
)


def test_registers_the_better_validation_model_as_champion(
    trained_registry: TrainingReport,
) -> None:
    best = max(trained_registry.candidates, key=lambda candidate: candidate.valid_pr_auc)

    assert trained_registry.champion == best.name
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION)
    assert str(version.version) == trained_registry.champion_version
    assert version.run_id == best.run_id
    assert version.tags["selected_by"] == "valid_pr_auc"


def test_both_candidates_are_scored_on_the_test_split(trained_registry: TrainingReport) -> None:
    names = [candidate.name for candidate in trained_registry.candidates]

    assert names == ["logistic-baseline", "lightgbm-optuna"]
    for candidate in trained_registry.candidates:
        assert candidate.test["pr_auc"] > candidate.test["churn_rate"]


def test_champion_loads_and_returns_probabilities(
    trained_registry: TrainingReport, customers: pd.DataFrame
) -> None:
    model = mlflow.pyfunc.load_model(champion_uri())
    sample = customers.drop(columns=[TARGET]).head(5)
    churn_probability = model.predict(sample)

    assert churn_probability.shape == (5, 2)
    assert ((churn_probability >= 0) & (churn_probability <= 1)).all()


def test_run_keeps_its_training_rows_for_drift(
    trained_registry: TrainingReport, customers: pd.DataFrame
) -> None:
    path = mlflow.artifacts.download_artifacts(
        run_id=trained_registry.candidates[0].run_id, artifact_path=REFERENCE_ARTIFACT
    )
    reference = pd.read_parquet(path)

    # Train + valid is 80% of the rows; ids are dropped because drift ignores them.
    assert len(reference) == pytest.approx(0.8 * len(customers), abs=2)
    assert ID_COLUMN not in reference


def test_tracking_uri_prefers_explicit_then_database(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ["MLFLOW_TRACKING_URI", "CHURNLENS_DB_HOST"]:
        monkeypatch.delenv(name, raising=False)
    assert tracking_uri_from_env() == "sqlite:///mlflow.db"

    monkeypatch.setenv("CHURNLENS_DB_HOST", "db.internal")
    monkeypatch.setenv("CHURNLENS_DB_USER", "mlflow")
    monkeypatch.setenv("CHURNLENS_DB_PASSWORD", "p@ss/word")
    assert tracking_uri_from_env() == (
        "postgresql+psycopg://mlflow:p%40ss%2Fword@db.internal:5432/mlflow?sslmode=require"
    )

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    assert tracking_uri_from_env() == "http://mlflow:5000"
