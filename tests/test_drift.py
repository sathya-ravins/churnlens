from pathlib import Path

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from churnlens.data import ID_COLUMN, TARGET
from churnlens.drift import (
    Action,
    ColumnDrift,
    DriftResult,
    _is_drifted,
    describe_change,
    latest_memo,
    load_champion,
    measure_drift,
    recommend,
    save_memo,
    write_memo,
)
from churnlens.model import features_and_label, lightgbm_pipeline, split_customers
from churnlens.train import TrainingReport


def _column(name: str, drifted: bool, score: float = 0.2) -> ColumnDrift:
    return ColumnDrift(name, "Wasserstein distance (normed)", score, 0.1, drifted, "moved")


def _result(drifted: int = 0, prediction: bool = False, pr_auc: float | None = None) -> DriftResult:
    columns = [_column(f"c{i}", i < drifted, score=0.1 + i / 100) for i in range(10)]
    return DriftResult(
        reference_rows=5000,
        current_rows=1000,
        columns=columns,
        prediction=_column("churn_probability", prediction),
        reference_mean_probability=0.26,
        current_mean_probability=0.31 if prediction else 0.26,
        reference_pr_auc=0.67 if pr_auc is not None else None,
        current_pr_auc=pr_auc,
    )


@pytest.mark.parametrize(
    ("method", "score", "drifted"),
    [
        ("Wasserstein distance (normed)", 0.15, True),
        ("Jensen-Shannon distance", 0.05, False),
        ("K-S p_value", 0.01, True),
        ("chi-square p_value", 0.30, False),
    ],
)
def test_drift_direction_depends_on_the_method(method: str, score: float, drifted: bool) -> None:
    threshold = 0.1 if "distance" in method else 0.05
    assert _is_drifted(method, score, threshold) is drifted


def test_describe_numeric_and_categorical_changes() -> None:
    assert describe_change("monthly_charges", pd.Series([50.0, 70.0]), pd.Series([66.0])) == (
        "mean rose from 60.00 to 66.00 (+10.0%)"
    )
    before = pd.Series(["One year"] * 6 + ["Month-to-month"] * 4)
    after = pd.Series(["One year"] * 3 + ["Month-to-month"] * 7)
    assert describe_change("contract", before, after) == (
        'share of "Month-to-month" rose from 40.0% to 70.0%'
    )


@pytest.mark.parametrize(
    ("result", "action"),
    [
        (_result(), Action.NO_ACTION),
        (_result(drifted=1), Action.WATCH),
        (_result(drifted=3), Action.INVESTIGATE),
        (_result(drifted=1, prediction=True), Action.INVESTIGATE),
        (_result(drifted=1, pr_auc=0.60), Action.RETRAIN),
        (_result(pr_auc=0.65), Action.NO_ACTION),
    ],
)
def test_recommendation_rules(result: DriftResult, action: Action) -> None:
    assert recommend(result) is action


def test_memo_names_the_largest_shifts_first() -> None:
    memo = write_memo(_result(drifted=4), week="2026-12-07")

    assert memo.headline == "4 of 10 inputs shifted this week. Recommendation: investigate."
    assert [row["column"] for row in memo.shifted] == ["c3", "c2", "c1", "c0"]
    assert "The largest shifts: c3: moved; c2: moved; c1: moved." in memo.paragraphs
    assert "concept drift" in memo.to_markdown()


def test_memo_reports_labelled_performance() -> None:
    memo = write_memo(_result(pr_auc=0.60), week="2026-12-07")

    assert memo.action == "retrain"
    assert any("PR-AUC is 0.600 against 0.670" in p and "(-0.070)" in p for p in memo.paragraphs)


def test_memo_round_trips_through_the_reports_folder(tmp_path: Path) -> None:
    assert latest_memo(tmp_path) is None
    older = write_memo(_result(), week="2026-11-30")
    newer = write_memo(_result(drifted=1), week="2026-12-07")
    save_memo(older, _result(), tmp_path)
    markdown = save_memo(newer, _result(drifted=1), tmp_path)

    assert latest_memo(tmp_path) == newer
    assert markdown.read_text().startswith("# Churn model drift memo, week of 2026-12-07")


@pytest.fixture(scope="module")
def drift_inputs(customers: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame]:
    split = split_customers(customers)
    reference = pd.concat([split.train, split.valid]).drop(columns=[ID_COLUMN])
    model = lightgbm_pipeline({"n_estimators": 80}).fit(*features_and_label(reference))
    return model, reference, split.test


def test_unchanged_customers_show_no_drift(
    drift_inputs: tuple[Pipeline, pd.DataFrame, pd.DataFrame],
) -> None:
    model, reference, test = drift_inputs

    result = measure_drift(reference, test, model, reference_pr_auc=0.66)

    assert result.drifted_columns == []
    assert not result.prediction.drifted
    assert result.current_pr_auc is not None
    assert recommend(result) is Action.NO_ACTION


def test_price_rise_is_found_and_described(
    drift_inputs: tuple[Pipeline, pd.DataFrame, pd.DataFrame],
) -> None:
    model, reference, test = drift_inputs
    week = test.drop(columns=[TARGET]).assign(monthly_charges=test["monthly_charges"] * 1.3)

    result = measure_drift(reference, week, model)

    assert result.drifted_columns[0].column == "monthly_charges"
    assert result.drifted_columns[0].change.startswith("mean rose")
    assert result.current_pr_auc is None


def test_loads_the_champion_with_its_held_out_score(trained_registry: TrainingReport) -> None:
    champion = load_champion()

    winner = next(c for c in trained_registry.candidates if c.name == trained_registry.champion)
    assert champion.test_pr_auc == pytest.approx(winner.test["pr_auc"])
    assert TARGET in champion.reference
    assert len(champion.reference) > 5000
