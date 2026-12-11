from collections.abc import Sequence
from itertools import combinations

import pandas as pd
import pytest

from churnlens.data import ID_COLUMN
from churnlens.planner import OfferTerms, customer_economics, plan_by_risk, plan_contacts


def _book(rows: Sequence[tuple[str, float, float]]) -> tuple[pd.DataFrame, pd.Series]:
    customers = pd.DataFrame(rows, columns=[ID_COLUMN, "monthly_charges", "p"])
    return customers.drop(columns="p"), customers["p"]


# With these terms an offer costs 0.2 x 3 = 0.6 months of charges, and the expected
# saving is P(churn) x 0.5 x 12 = 6 x P(churn) months, so net is (6p - 0.6) x monthly.
TERMS = OfferTerms(
    budget=100, discount=0.2, discount_months=3, contact_cost=0, save_rate=0.5, horizon_months=12
)


def test_economics_follow_the_formula() -> None:
    customers, p = _book([("0001-AAAAA", 50.0, 0.4)])

    row = customer_economics(customers, p, TERMS).iloc[0]

    assert row["offer_cost"] == pytest.approx(30.0)
    assert row["expected_saved"] == pytest.approx(0.4 * 0.5 * 50 * 12)
    assert row["expected_net"] == pytest.approx(120 - 30)


def test_cheap_high_risk_customer_loses_to_expensive_medium_risk_one() -> None:
    # Budget 100 fits either the two cheap customers or the one expensive one.
    customers, p = _book(
        [("0001-AAAAA", 40.0, 0.9), ("0002-BBBBB", 40.0, 0.85), ("0003-CCCCC", 160.0, 0.6)]
    )

    plan = plan_contacts(customers, p, TERMS)
    by_risk = plan_by_risk(customers, p, TERMS)

    assert plan.contacts[ID_COLUMN].tolist() == ["0003-CCCCC"]
    assert sorted(by_risk.contacts[ID_COLUMN]) == ["0001-AAAAA", "0002-BBBBB"]
    assert plan.expected_net > by_risk.expected_net
    assert plan.optimal


def test_never_contacts_customers_with_negative_net_value() -> None:
    customers, p = _book([("0001-AAAAA", 80.0, 0.05), ("0002-BBBBB", 80.0, 0.5)])

    plan = plan_contacts(customers, p, OfferTerms(**{**TERMS.__dict__, "budget": 10_000}))

    assert plan.contacts[ID_COLUMN].tolist() == ["0002-BBBBB"]
    assert plan.candidates == 1


def test_empty_plan_when_nobody_is_worth_contacting() -> None:
    customers, p = _book([("0001-AAAAA", 80.0, 0.01)])

    plan = plan_contacts(customers, p, TERMS)

    assert plan.contacts.empty
    assert plan.spend == 0


def test_matches_brute_force_on_a_small_book() -> None:
    rows = [
        (f"{i:04d}-ABCDE", monthly, probability)
        for i, (monthly, probability) in enumerate(
            [(20, 0.9), (35, 0.7), (55, 0.4), (70, 0.35), (90, 0.3), (105, 0.6), (25, 0.5)]
        )
    ]
    customers, p = _book(rows)
    economics = customer_economics(customers, p, TERMS)
    best = max(
        (
            economics.loc[list(subset), "expected_net"].sum()
            for size in range(len(rows) + 1)
            for subset in combinations(range(len(rows)), size)
            if economics.loc[list(subset), "offer_cost"].sum() <= TERMS.budget
        ),
    )

    plan = plan_contacts(customers, p, TERMS)

    assert plan.spend <= TERMS.budget
    assert plan.expected_net == pytest.approx(best, abs=0.05)


@pytest.mark.parametrize(
    "change",
    [{"budget": -1}, {"discount": 1.5}, {"save_rate": -0.1}, {"horizon_months": 0}],
)
def test_terms_reject_impossible_values(change: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=r"cannot|between|positive"):
        OfferTerms(**change)  # type: ignore[arg-type]
