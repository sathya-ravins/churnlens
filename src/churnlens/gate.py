"""Evaluation gate run in CI: the champion must not fall below the recorded baseline.

    python -m churnlens.gate --trials 20

Trains into a throwaway MLflow store, so CI never touches a real registry. Exits 1 and
lists every failed check when the champion is worse than eval/baseline.json allows.
"""

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from churnlens.data import DEFAULT_RAW_PATH, load_customers
from churnlens.train import TrainingReport, train_and_register

DEFAULT_BASELINE = Path("eval/baseline.json")


@dataclass(frozen=True)
class Check:
    name: str
    value: float
    limit: float
    passed: bool


def check_champion(report: TrainingReport, baseline: dict[str, float]) -> list[Check]:
    champion = next(c for c in report.candidates if c.name == report.champion)
    test = champion.test
    # PR-AUC of a random ranking equals the churn rate, so this is "times better than random".
    lift = test["pr_auc"] / test["churn_rate"]
    return [
        Check(
            "test PR-AUC",
            test["pr_auc"],
            baseline["min_test_pr_auc"],
            test["pr_auc"] >= baseline["min_test_pr_auc"],
        ),
        Check(
            "test Brier score",
            test["brier"],
            baseline["max_test_brier"],
            test["brier"] <= baseline["max_test_brier"],
        ),
        Check(
            "PR-AUC lift over random",
            lift,
            baseline["min_lift_over_churn_rate"],
            lift >= baseline["min_lift_over_churn_rate"],
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--data", type=Path, default=DEFAULT_RAW_PATH)
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text())
    customers = load_customers(args.data)
    with tempfile.TemporaryDirectory() as folder:
        report = train_and_register(
            customers,
            tracking_uri=f"sqlite:///{Path(folder) / 'mlflow.db'}",
            n_trials=args.trials,
            artifact_location=(Path(folder) / "artifacts").as_uri(),
        )
    checks = check_champion(report, baseline)

    print(f"champion: {report.champion} ({args.trials} Optuna trials)")
    print("| Check | Value | Limit | Result |\n|---|---:|---:|---|")
    for check in checks:
        result = "pass" if check.passed else "FAIL"
        print(f"| {check.name} | {check.value:.4f} | {check.limit:.4f} | {result} |")
    return 0 if all(check.passed for check in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
