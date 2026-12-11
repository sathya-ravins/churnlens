"""Weekly drift check and the plain-English memo built from it.

Evidently measures how far each input column, and the model's predicted churn
probability, has moved between the training rows (reference) and this week's customers
(current). The memo is written by fixed templates from those numbers, so the same
statistics always give the same sentences and nothing is invented.

    python -m churnlens.drift --current data/current/week.csv --out reports
"""

import argparse
import json
from dataclasses import asdict, dataclass, field
from datetime import date
from enum import StrEnum
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from churnlens.data import CATEGORIES, ID_COLUMN, NUMERIC_COLUMNS, TARGET, local_copy, parse_raw
from churnlens.train import (
    CHAMPION,
    MODEL_NAME,
    REFERENCE_ARTIFACT,
    champion_uri,
    tracking_uri_from_env,
)

PREDICTION = "churn_probability"
# Above this share of drifted inputs, the input mix has changed enough that the model's
# training data no longer describes the book well.
DRIFTED_SHARE_TO_INVESTIGATE = 0.3
# A drop in PR-AUC on labelled recent customers larger than this is treated as the
# relationship between inputs and churn having changed (concept drift).
PR_AUC_DROP_TO_RETRAIN = 0.05
TOP_COLUMNS_IN_MEMO = 3


class Action(StrEnum):
    NO_ACTION = "no action"
    WATCH = "watch"
    INVESTIGATE = "investigate"
    RETRAIN = "retrain"


@dataclass(frozen=True)
class ColumnDrift:
    column: str
    method: str
    score: float
    threshold: float
    drifted: bool
    change: str


@dataclass(frozen=True)
class DriftResult:
    reference_rows: int
    current_rows: int
    columns: list[ColumnDrift]
    prediction: ColumnDrift
    reference_mean_probability: float
    current_mean_probability: float
    reference_pr_auc: float | None = None
    current_pr_auc: float | None = None

    @property
    def drifted_columns(self) -> list[ColumnDrift]:
        """Drifted inputs, the largest relative move first."""
        drifted = [column for column in self.columns if column.drifted]
        return sorted(drifted, key=lambda c: c.score / c.threshold, reverse=True)

    @property
    def drifted_share(self) -> float:
        return len(self.drifted_columns) / len(self.columns)

    @property
    def pr_auc_drop(self) -> float | None:
        if self.reference_pr_auc is None or self.current_pr_auc is None:
            return None
        return self.reference_pr_auc - self.current_pr_auc


def _is_drifted(method: str, score: float, threshold: float) -> bool:
    # Evidently uses p-value tests on small samples (drift when the p-value is low) and
    # distance measures on large ones (drift when the distance is high).
    if "p_value" in method:
        return score < threshold
    return score >= threshold


def describe_change(column: str, reference: pd.Series, current: pd.Series) -> str:
    """One phrase on how a column moved: mean for numbers, biggest share move otherwise."""
    if column in CATEGORIES:
        values = sorted(set(reference) | set(current))
        before = reference.value_counts(normalize=True).reindex(values, fill_value=0.0)
        after = current.value_counts(normalize=True).reindex(values, fill_value=0.0)
        old_shares, new_shares = before.to_numpy(dtype=float), after.to_numpy(dtype=float)
        moves = [float(move) for move in new_shares - old_shares]
        # With two values one rises exactly as much as the other falls; name the riser.
        biggest = max(range(len(values)), key=lambda i: (round(abs(moves[i]), 9), moves[i] > 0))
        moved, old, new = values[biggest], old_shares[biggest], new_shares[biggest]
        verb = "rose" if new > old else "fell"
        return f'share of "{moved}" {verb} from {old:.1%} to {new:.1%}'
    old_mean, new_mean = float(reference.mean()), float(current.mean())
    verb = "rose" if new_mean > old_mean else "fell"
    relative = f" ({new_mean / old_mean - 1:+.1%})" if old_mean else ""
    return f"mean {verb} from {old_mean:,.2f} to {new_mean:,.2f}{relative}"


def measure_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    model: Pipeline,
    reference_pr_auc: float | None = None,
) -> DriftResult:
    """Compare current customers with the reference rows.

    reference_pr_auc must be measured out of sample (the champion's test score). The
    reference rows are the training rows, so a PR-AUC computed on them would be
    optimistic and every labelled week would look like a drop. When the current batch
    carries labels, its PR-AUC is compared with that figure."""
    reference_x = reference.drop(columns=[TARGET, ID_COLUMN], errors="ignore")
    current_x = current.drop(columns=[TARGET, ID_COLUMN], errors="ignore")
    reference_x = reference_x.assign(**{PREDICTION: model.predict_proba(reference_x)[:, 1]})
    current_x = current_x.assign(**{PREDICTION: model.predict_proba(current_x)[:, 1]})

    definition = DataDefinition(
        numerical_columns=[*NUMERIC_COLUMNS, PREDICTION], categorical_columns=list(CATEGORIES)
    )
    snapshot = Report([DataDriftPreset()]).run(
        Dataset.from_pandas(current_x, data_definition=definition),
        Dataset.from_pandas(reference_x, data_definition=definition),
    )
    drifts: dict[str, ColumnDrift] = {}
    for metric in snapshot.dict()["metrics"]:
        config = metric["config"]
        if not config["type"].endswith("ValueDrift"):
            continue
        name, method = config["column"], config["method"]
        score, threshold = float(metric["value"]), float(config["threshold"])
        drifts[name] = ColumnDrift(
            column=name,
            method=method,
            score=score,
            threshold=threshold,
            drifted=_is_drifted(method, score, threshold),
            change=describe_change(name, reference_x[name], current_x[name]),
        )

    labelled = TARGET in current
    return DriftResult(
        reference_rows=len(reference),
        current_rows=len(current),
        columns=[drifts[name] for name in [*CATEGORIES, *NUMERIC_COLUMNS]],
        prediction=drifts[PREDICTION],
        reference_mean_probability=float(reference_x[PREDICTION].mean()),
        current_mean_probability=float(current_x[PREDICTION].mean()),
        reference_pr_auc=reference_pr_auc,
        current_pr_auc=(
            float(average_precision_score(current[TARGET], current_x[PREDICTION]))
            if labelled
            else None
        ),
    )


def recommend(result: DriftResult) -> Action:
    drop = result.pr_auc_drop
    if drop is not None and drop > PR_AUC_DROP_TO_RETRAIN:
        return Action.RETRAIN
    if result.prediction.drifted or result.drifted_share >= DRIFTED_SHARE_TO_INVESTIGATE:
        return Action.INVESTIGATE
    if result.drifted_columns:
        return Action.WATCH
    return Action.NO_ACTION


_ACTION_TEXT = {
    Action.NO_ACTION: "No action needed. Keep the current model and check again next week.",
    Action.WATCH: (
        "Watch. Some inputs moved but the model's predictions did not. Note the columns "
        "below and check whether the move continues next week."
    ),
    Action.INVESTIGATE: (
        "Investigate. The customer mix has changed enough to move the model's predictions. "
        "Find out what caused the shift (pricing, a campaign, a data pipeline change) before "
        "using this week's contact list, and plan a retrain once labels for these customers "
        "are available."
    ),
    Action.RETRAIN: (
        "Retrain. On customers whose outcome is now known, the model ranks churners "
        "noticeably worse than at training time, so the link between inputs and churn has "
        "changed. Retrain on recent labelled data and compare against the champion before "
        "promoting."
    ),
}


@dataclass(frozen=True)
class Memo:
    week: str
    action: str
    headline: str
    paragraphs: list[str]
    shifted: list[dict[str, str]] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [f"# Churn model drift memo, week of {self.week}", "", f"**{self.headline}**", ""]
        for paragraph in self.paragraphs:
            lines += [paragraph, ""]
        if self.shifted:
            lines += ["| Column | What changed | Drift score | Threshold |", "|---|---|---:|---:|"]
            lines += [
                f"| {row['column']} | {row['change']} | {row['score']} | {row['threshold']} |"
                for row in self.shifted
            ]
            lines.append("")
        return "\n".join(lines)


def write_memo(result: DriftResult, week: str) -> Memo:
    action = recommend(result)
    drifted = result.drifted_columns
    count = len(drifted)
    if count == 0:
        headline = f"No input moved beyond its threshold this week. Recommendation: {action}."
    else:
        headline = (
            f"{count} of {len(result.columns)} inputs shifted this week. Recommendation: {action}."
        )

    paragraphs = [
        f"This week's {result.current_rows:,} customers were compared with the "
        f"{result.reference_rows:,} customers the model was trained on."
    ]
    if drifted:
        top = drifted[:TOP_COLUMNS_IN_MEMO]
        described = "; ".join(f"{c.column}: {c.change}" for c in top)
        paragraphs.append(f"The largest shifts: {described}.")

    old_p, new_p = result.reference_mean_probability, result.current_mean_probability
    if result.prediction.drifted:
        paragraphs.append(
            f"Predicted churn moved with it: the average predicted probability went from "
            f"{old_p:.1%} to {new_p:.1%}, beyond the drift threshold."
        )
    else:
        paragraphs.append(
            f"Predicted churn is stable: the average predicted probability is {new_p:.1%} "
            f"against {old_p:.1%} at training time."
        )

    current_pr_auc, reference_pr_auc = result.current_pr_auc, result.reference_pr_auc
    if current_pr_auc is None or reference_pr_auc is None:
        paragraphs.append(
            "Outcomes for these customers are not known yet, so this checks data drift only. "
            "Whether the model still ranks churners well (concept drift) can only be "
            "checked once labels arrive."
        )
    else:
        paragraphs.append(
            f"Outcomes are known for these customers: PR-AUC is {current_pr_auc:.3f} "
            f"against {reference_pr_auc:.3f} on held-out customers at training time "
            f"({current_pr_auc - reference_pr_auc:+.3f})."
        )
    paragraphs.append(_ACTION_TEXT[action])

    shifted = [
        {
            "column": c.column,
            "change": c.change,
            "score": f"{c.score:.3f}",
            "threshold": f"{c.threshold:.3f}",
        }
        for c in drifted
    ]
    return Memo(
        week=week, action=str(action), headline=headline, paragraphs=paragraphs, shifted=shifted
    )


@dataclass(frozen=True)
class Champion:
    model: Pipeline
    reference: pd.DataFrame
    test_pr_auc: float


def load_champion() -> Champion:
    """The champion model, the rows it was trained on and its held-out PR-AUC."""
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, CHAMPION)
    run_id = str(version.run_id)
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=REFERENCE_ARTIFACT)
    return Champion(
        model=mlflow.sklearn.load_model(champion_uri()),
        reference=pd.read_parquet(path),
        test_pr_auc=float(client.get_run(run_id).data.metrics["test_pr_auc"]),
    )


def save_memo(memo: Memo, result: DriftResult, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"drift-{memo.week}"
    stem.with_suffix(".md").write_text(memo.to_markdown())
    payload = {"memo": asdict(memo), "statistics": asdict(result)}
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2, default=_json_default))
    return stem.with_suffix(".md")


def _json_default(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialise {type(value).__name__}")


def latest_memo(folder: Path) -> Memo | None:
    files = sorted(folder.glob("drift-*.json"))
    if not files:
        return None
    return Memo(**json.loads(files[-1].read_text())["memo"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--current", required=True, help="CSV in the source layout: a path or an s3:// URI"
    )
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--week", default=date.today().isoformat())
    parser.add_argument("--tracking-uri", default=tracking_uri_from_env())
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    champion = load_champion()
    current_path = local_copy(args.current)
    current = parse_raw(pd.read_csv(current_path, dtype={"TotalCharges": str, "customerID": str}))
    result = measure_drift(champion.reference, current, champion.model, champion.test_pr_auc)
    memo = write_memo(result, args.week)
    path = save_memo(memo, result, args.out)
    print(memo.to_markdown())
    print(f"written to {path}")


if __name__ == "__main__":
    main()
