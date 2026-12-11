"""Budgeted retention planner: who to contact for the most expected saved revenue.

Each contacted customer gets a discount offer. The economics, per customer:

    expected saved revenue = P(churn) x save rate x monthly charge x horizon months
    offer cost             = contact cost + discount x monthly charge x discount months

Everyone contacted is assumed to take the discount, including customers who would have
stayed anyway, so the offer cost is certain while the saving is only expected. That is
what makes "contact the highest-risk customers first" a poor rule: a high-risk customer
on a cheap plan can be worth less than a medium-risk one on an expensive plan.

Choosing customers to maximise total expected net saving under a fixed budget is a 0/1
knapsack. OR-Tools solves it exactly with branch and bound; money is converted to whole
cents because the solver works in integers.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from ortools.algorithms.python import knapsack_solver

from churnlens.data import ID_COLUMN


@dataclass(frozen=True)
class OfferTerms:
    budget: float = 5000.0
    discount: float = 0.20
    discount_months: int = 3
    contact_cost: float = 2.0
    save_rate: float = 0.30
    horizon_months: int = 12

    def __post_init__(self) -> None:
        if self.budget < 0 or self.contact_cost < 0:
            raise ValueError("budget and contact cost cannot be negative")
        if not 0 <= self.discount <= 1 or not 0 <= self.save_rate <= 1:
            raise ValueError("discount and save rate are fractions between 0 and 1")
        if self.discount_months < 0 or self.horizon_months < 1:
            raise ValueError("months must be positive")


@dataclass(frozen=True)
class Plan:
    contacts: pd.DataFrame
    candidates: int
    spend: float
    expected_saved: float
    optimal: bool

    @property
    def expected_net(self) -> float:
        return self.expected_saved - self.spend


def customer_economics(
    customers: pd.DataFrame, churn_probability: pd.Series, terms: OfferTerms
) -> pd.DataFrame:
    """Per-customer offer cost, expected saved revenue and expected net value."""
    monthly = customers["monthly_charges"].to_numpy()
    probability = churn_probability.to_numpy()
    offer_cost = terms.contact_cost + terms.discount * monthly * terms.discount_months
    expected_saved = probability * terms.save_rate * monthly * terms.horizon_months
    return pd.DataFrame(
        {
            ID_COLUMN: customers[ID_COLUMN].to_numpy(),
            "churn_probability": probability,
            "monthly_charges": monthly,
            "offer_cost": offer_cost,
            "expected_saved": expected_saved,
            "expected_net": expected_saved - offer_cost,
        }
    )


def _cents(amounts: np.ndarray) -> list[int]:
    return [int(value) for value in np.round(amounts * 100)]


def _summarise(chosen: pd.DataFrame, candidates: int, optimal: bool) -> Plan:
    ordered = chosen.sort_values("expected_net", ascending=False).reset_index(drop=True)
    return Plan(
        contacts=ordered,
        candidates=candidates,
        spend=float(ordered["offer_cost"].sum()),
        expected_saved=float(ordered["expected_saved"].sum()),
        optimal=optimal,
    )


def plan_contacts(
    customers: pd.DataFrame,
    churn_probability: pd.Series,
    terms: OfferTerms,
    time_limit_seconds: float = 10.0,
) -> Plan:
    """Exact budgeted selection. Customers whose expected net value is not positive are
    never contacted, even when budget is left over."""
    economics = customer_economics(customers, churn_probability, terms)
    worth_it = economics[economics["expected_net"] > 0].reset_index(drop=True)
    if worth_it.empty:
        return _summarise(worth_it, 0, optimal=True)

    solver = knapsack_solver.KnapsackSolver(
        knapsack_solver.SolverType.KNAPSACK_MULTIDIMENSION_BRANCH_AND_BOUND_SOLVER,
        "retention",
    )
    solver.set_time_limit(time_limit_seconds)
    solver.init(
        _cents(worth_it["expected_net"].to_numpy()),
        [_cents(worth_it["offer_cost"].to_numpy())],
        [int(terms.budget * 100)],
    )
    solver.solve()
    chosen = [solver.best_solution_contains(i) for i in range(len(worth_it))]
    return _summarise(worth_it[chosen], len(worth_it), solver.is_solution_optimal())


def plan_by_risk(customers: pd.DataFrame, churn_probability: pd.Series, terms: OfferTerms) -> Plan:
    """The usual rule, for comparison: contact the highest P(churn) first until the
    next offer no longer fits the budget."""
    economics = customer_economics(customers, churn_probability, terms)
    ranked = economics.sort_values("churn_probability", ascending=False)
    within_budget = ranked[ranked["offer_cost"].cumsum() <= terms.budget]
    return _summarise(within_budget, len(economics), optimal=False)
