"""Per-customer reasons from SHAP values, reported per source column.

The pipelines one-hot encode categories, so SHAP returns one value per dummy column.
Summing the dummies of a column gives that column's contribution, which is the unit a
retention agent can act on ("on a month-to-month contract"), not "contract_Two year = 0".
"""

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from churnlens.data import CATEGORIES, NUMERIC_COLUMNS


@dataclass(frozen=True)
class Reason:
    feature: str
    value: str
    log_odds: float

    @property
    def raises_risk(self) -> bool:
        return self.log_odds > 0


def _source_columns(prep: ColumnTransformer) -> list[str]:
    """For each encoded output column, the input column it came from."""
    encoder = prep.named_transformers_["cat"]
    sources: list[str] = []
    for column, categories in zip(CATEGORIES, encoder.categories_, strict=True):
        sources.extend([column] * len(categories))
    sources.extend(NUMERIC_COLUMNS)
    return sources


class Explainer:
    def __init__(self, pipeline: Pipeline, background: pd.DataFrame) -> None:
        self._prep: ColumnTransformer = pipeline.named_steps["prep"]
        model = pipeline.named_steps["model"]
        if isinstance(model, lgb.LGBMClassifier):
            self._shap = shap.TreeExplainer(model)
        else:
            # A linear model needs a background sample to define the "average" customer.
            self._shap = shap.LinearExplainer(model, self._prep.transform(background.head(500)))
        self._sources = _source_columns(self._prep)

    def contributions(self, customers: pd.DataFrame) -> pd.DataFrame:
        """Log-odds contribution of every source column, one row per customer."""
        encoded = self._prep.transform(customers)
        values = np.asarray(self._shap.shap_values(encoded))
        per_dummy = pd.DataFrame(values, columns=self._sources, index=customers.index)
        return per_dummy.T.groupby(level=0, sort=False).sum().T

    def top_reasons(self, customers: pd.DataFrame, limit: int = 3) -> list[list[Reason]]:
        """The columns pushing each customer's churn risk up the most, largest first."""
        contributions = self.contributions(customers)
        reasons: list[list[Reason]] = []
        for index, row in contributions.iterrows():
            ranked = row[row > 0].sort_values(ascending=False).head(limit)
            reasons.append(
                [
                    Reason(str(feature), _display(customers.at[index, feature]), float(value))
                    for feature, value in ranked.items()
                ]
            )
        return reasons


def _display(value: object) -> str:
    if isinstance(value, float):
        return "none" if np.isnan(value) else f"{value:g}"
    return str(value)
