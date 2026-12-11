import json
from pathlib import Path

import pytest

from churnlens.gate import DEFAULT_BASELINE, check_champion
from churnlens.train import CandidateResult, TrainingReport


def _report(pr_auc: float, brier: float) -> TrainingReport:
    test = {"pr_auc": pr_auc, "roc_auc": 0.84, "brier": brier, "churn_rate": 0.265}
    candidate = CandidateResult("lightgbm-optuna", "run", "models:/m-1", 0.68, test)
    baseline = CandidateResult("logistic-baseline", "run0", "models:/m-0", 0.65, test)
    return TrainingReport(
        "2026-12-11T00:00:00+00:00", 7043, "lightgbm-optuna", "1", [baseline, candidate]
    )


@pytest.fixture
def baseline() -> dict[str, float]:
    recorded: dict[str, float] = json.loads(Path(DEFAULT_BASELINE).read_text())
    return recorded


def test_recorded_champion_passes(baseline: dict[str, float]) -> None:
    checks = check_champion(_report(pr_auc=0.668, brier=0.137), baseline)

    assert all(check.passed for check in checks)


@pytest.mark.parametrize(
    ("pr_auc", "brier", "failed"),
    [
        (0.60, 0.137, {"test PR-AUC"}),
        (0.50, 0.137, {"test PR-AUC", "PR-AUC lift over random"}),
        (0.668, 0.20, {"test Brier score"}),
    ],
)
def test_worse_champion_fails(
    baseline: dict[str, float], pr_auc: float, brier: float, failed: set[str]
) -> None:
    checks = check_champion(_report(pr_auc, brier), baseline)

    assert {check.name for check in checks if not check.passed} == failed


def test_floor_is_below_the_baseline_it_came_from(baseline: dict[str, float]) -> None:
    recorded = json.loads(Path("docs/results/training-2026-12-11.json").read_text())
    logistic = next(c for c in recorded["candidates"] if c["name"] == "logistic-baseline")

    assert baseline["min_test_pr_auc"] <= logistic["test"]["pr_auc"]
    assert baseline["max_test_brier"] >= logistic["test"]["brier"]
