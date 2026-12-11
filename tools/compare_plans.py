"""Compare the knapsack plan with "highest risk first" on the held-out test customers.

Uses the champion from the local MLflow registry and prints a Markdown table, so the
numbers in docs/results come straight from this script.

    PYTHONPATH=src python tools/compare_plans.py --budgets 500 1000 2000 5000
"""

import argparse
import time

import mlflow
import pandas as pd

from churnlens.data import TARGET, load_customers
from churnlens.model import split_customers
from churnlens.planner import OfferTerms, plan_by_risk, plan_contacts
from churnlens.train import DEFAULT_TRACKING_URI, champion_uri


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--budgets", type=float, nargs="+", default=[500, 1000, 2000, 5000])
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    model = mlflow.sklearn.load_model(champion_uri())
    test = split_customers(load_customers()).test.drop(columns=[TARGET]).reset_index(drop=True)
    probability = pd.Series(model.predict_proba(test.drop(columns=["customer_id"]))[:, 1])

    print(f"Test customers: {len(test)}. Terms: {OfferTerms(budget=0)}\n")
    print(
        "| Budget $ | Knapsack contacts | Knapsack net $ | By-risk contacts | By-risk net $ "
        "| Gain | Optimal | Solve s |"
    )
    print("|---:|---:|---:|---:|---:|---:|:---:|---:|")
    for budget in args.budgets:
        terms = OfferTerms(budget=budget)
        started = time.perf_counter()
        optimised = plan_contacts(test, probability, terms)
        elapsed = time.perf_counter() - started
        by_risk = plan_by_risk(test, probability, terms)
        gain = optimised.expected_net / by_risk.expected_net - 1
        print(
            f"| {budget:,.0f} | {len(optimised.contacts)} | {optimised.expected_net:,.0f} "
            f"| {len(by_risk.contacts)} | {by_risk.expected_net:,.0f} | {gain:+.1%} "
            f"| {'yes' if optimised.optimal else 'no'} | {elapsed:.2f} |"
        )


if __name__ == "__main__":
    main()
