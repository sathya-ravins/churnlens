"""Write a synthetic "this week" customer batch for the drift job.

The public dataset is one snapshot with no dates, so there is no real next week. This
takes the held-out test customers and applies a named, documented change, so the drift
job and memo can be exercised end to end. Every output is synthetic.

    PYTHONPATH=src python tools/simulate_week.py price-rise data/current/price-rise.csv

Scenarios:
  stable          a resample of the test customers, no change
  price-rise      fibre customers' monthly charge up 15%
  contract-shift  40% of one- and two-year customers moved to month-to-month
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from churnlens.data import DEFAULT_RAW_PATH, ID_COLUMN, TARGET, load_customers
from churnlens.model import SEED, split_customers

# Inverse of the renames in churnlens.data, so the output matches the source layout.
SOURCE_NAMES = {
    ID_COLUMN: "customerID",
    "senior_citizen": "SeniorCitizen",
    "has_partner": "Partner",
    "has_dependents": "Dependents",
    "tenure_months": "tenure",
    "phone_service": "PhoneService",
    "multiple_lines": "MultipleLines",
    "internet_service": "InternetService",
    "online_security": "OnlineSecurity",
    "online_backup": "OnlineBackup",
    "device_protection": "DeviceProtection",
    "tech_support": "TechSupport",
    "streaming_tv": "StreamingTV",
    "streaming_movies": "StreamingMovies",
    "contract": "Contract",
    "paperless_billing": "PaperlessBilling",
    "payment_method": "PaymentMethod",
    "monthly_charges": "MonthlyCharges",
    "total_charges": "TotalCharges",
    TARGET: "Churn",
}


def apply_scenario(customers: pd.DataFrame, scenario: str, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    week = customers.sample(frac=1.0, replace=True, random_state=seed).copy()
    week[ID_COLUMN] = [f"{i:04d}-WEEKX" for i in range(len(week))]
    if scenario == "price-rise":
        fibre = week["internet_service"] == "Fiber optic"
        week.loc[fibre, "monthly_charges"] = (week.loc[fibre, "monthly_charges"] * 1.15).round(2)
    elif scenario == "contract-shift":
        fixed_term = week["contract"] != "Month-to-month"
        moved = fixed_term & (rng.random(len(week)) < 0.4)
        week.loc[moved, "contract"] = "Month-to-month"
    elif scenario != "stable":
        raise ValueError(f"unknown scenario {scenario!r}")
    return week


def to_source_layout(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.rename(columns=SOURCE_NAMES)
    out["Churn"] = out["Churn"].map({1: "Yes", 0: "No"})
    out["TotalCharges"] = out["TotalCharges"].map(lambda v: " " if pd.isna(v) else f"{v:g}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scenario", choices=["stable", "price-rise", "contract-shift"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    test = split_customers(load_customers(DEFAULT_RAW_PATH)).test
    week = apply_scenario(test, args.scenario)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    to_source_layout(week).to_csv(args.out, index=False)
    print(f"wrote {len(week)} synthetic customers ({args.scenario}) to {args.out}")


if __name__ == "__main__":
    main()
