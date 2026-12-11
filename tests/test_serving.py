import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from churnlens.data import ID_COLUMN, TARGET
from churnlens.drift import Memo
from churnlens.explain import Explainer
from churnlens.model import baseline_pipeline, features_and_label, lightgbm_pipeline
from churnlens.serving import MAX_BATCH, create_app


@pytest.fixture(scope="module")
def lightgbm_model(customers: pd.DataFrame) -> Pipeline:
    features, label = features_and_label(customers.drop(columns=[ID_COLUMN]))
    return lightgbm_pipeline({"n_estimators": 60, "num_leaves": 15}).fit(features, label)


@pytest.fixture(scope="module")
def book(customers: pd.DataFrame) -> pd.DataFrame:
    return customers.drop(columns=[TARGET]).head(400)


@pytest.fixture(scope="module")
def reports(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("reports")


@pytest.fixture(scope="module")
def app(lightgbm_model: Pipeline, book: pd.DataFrame, reports: Path) -> FastAPI:
    return create_app(lightgbm_model, book, model_label="test-model", reports=reports)


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


def _records(book: pd.DataFrame, count: int) -> list[dict[str, Any]]:
    # Through JSON, as a client would send them; NaN becomes null.
    records = [
        {str(key): value for key, value in row.items()}
        for row in book.head(count).astype(object).to_dict("records")
    ]
    for record in records:
        if pd.isna(record["total_charges"]):
            record["total_charges"] = None
    return records


def test_health_reports_model_and_book(client: TestClient) -> None:
    response = client.get("/healthz")

    assert response.json() == {"status": "ok", "model": "test-model", "customers": 400}


def test_score_returns_probability_and_reasons(client: TestClient, book: pd.DataFrame) -> None:
    response = client.post("/api/score", json={"customers": _records(book, 3)})

    assert response.status_code == 200
    scores = response.json()["scores"]
    assert [s["customer_id"] for s in scores] == book[ID_COLUMN].head(3).tolist()
    for entry in scores:
        assert 0 <= entry["churn_probability"] <= 1
        assert all(reason["log_odds"] > 0 for reason in entry["reasons"])


def test_score_matches_the_pipeline(
    client: TestClient, book: pd.DataFrame, lightgbm_model: Pipeline
) -> None:
    response = client.post("/api/score", json={"customers": _records(book, 5)})

    served = [s["churn_probability"] for s in response.json()["scores"]]
    direct = lightgbm_model.predict_proba(book.head(5).drop(columns=[ID_COLUMN]))[:, 1]
    assert served == pytest.approx(direct.tolist())


def test_score_rejects_schema_violations(client: TestClient, book: pd.DataFrame) -> None:
    records = _records(book, 2)
    records[0]["contract"] = "Lifetime"
    records[1]["tenure_months"] = -3

    response = client.post("/api/score", json={"customers": records})

    assert response.status_code == 422
    failed = {problem["column"] for problem in response.json()["detail"]["schema_errors"]}
    # The row-level total_charges rule also fails for the negative tenure, and reports
    # that row's other columns, so only check the two column rules are present.
    assert {"contract", "tenure_months"} <= failed


def test_score_rejects_empty_and_oversized_batches(client: TestClient, book: pd.DataFrame) -> None:
    assert client.post("/api/score", json={"customers": []}).status_code == 422
    too_many = _records(book, 1) * (MAX_BATCH + 1)
    assert client.post("/api/score", json={"customers": too_many}).status_code == 413


def test_book_page_ranks_customers(client: TestClient) -> None:
    response = client.get("/", params={"limit": 25})

    assert response.status_code == 200
    assert "CUSTOMER BOOK" in response.text
    assert response.text.count('hx-get="/customers/') == 25


def test_htmx_filter_returns_only_rows(client: TestClient, book: pd.DataFrame) -> None:
    response = client.get(
        "/", params={"contract": "Two year", "limit": 250}, headers={"HX-Request": "true"}
    )

    assert "<html" not in response.text
    two_year = int((book["contract"] == "Two year").sum())
    assert response.text.count("<tr ") == min(two_year, 250)
    assert "Month-to-month" not in response.text


def test_customer_detail_lists_every_feature(client: TestClient, book: pd.DataFrame) -> None:
    customer_id = book[ID_COLUMN].iloc[0]

    response = client.get(f"/customers/{customer_id}")

    assert response.status_code == 200
    assert "contract" in response.text
    assert "monthly_charges" in response.text
    assert client.get("/customers/0000-NOONE").status_code == 404


@pytest.mark.parametrize("kind", ["lightgbm", "logistic"])
def test_contributions_add_up_to_the_models_log_odds(
    kind: str, customers: pd.DataFrame, lightgbm_model: Pipeline
) -> None:
    features, label = features_and_label(customers.drop(columns=[ID_COLUMN]))
    model = lightgbm_model if kind == "lightgbm" else baseline_pipeline().fit(features, label)
    sample = features.head(20)

    contributions = Explainer(model, features).contributions(sample)

    assert set(contributions.columns) == set(features.columns)
    probability = model.predict_proba(sample)[:, 1]
    log_odds = np.log(probability / (1 - probability))
    # SHAP is additive: a constant base value plus the contributions gives the model's
    # log-odds, so their difference must be the same for every customer.
    base = log_odds - contributions.sum(axis=1).to_numpy()
    assert base.std() == pytest.approx(0, abs=1e-6)


def test_plan_api_beats_or_matches_the_risk_rule(client: TestClient) -> None:
    response = client.post("/api/plan", json={"budget": 2000})

    assert response.status_code == 200
    body = response.json()
    assert body["optimised"]["spend"] <= 2000
    assert body["by_risk"]["spend"] <= 2000
    assert body["optimised"]["expected_net"] >= body["by_risk"]["expected_net"]
    assert len(body["customer_ids"]) == body["optimised"]["contacts"]


def test_plan_api_rejects_impossible_terms(client: TestClient) -> None:
    response = client.post("/api/plan", json={"save_rate": 2})

    assert response.status_code == 422


def test_planner_page_and_htmx_update(client: TestClient) -> None:
    page = client.get("/planner")
    update = client.post("/planner", data={"budget": "500", "save_rate": "0.4"})

    assert "RETENTION PLANNER" in page.text
    assert "KNAPSACK" in update.text
    assert "<html" not in update.text
    assert "budget=500.0" in update.text


def test_contact_list_downloads_as_csv(client: TestClient) -> None:
    response = client.get("/planner.csv", params={"budget": 300})

    assert response.headers["content-type"].startswith("text/csv")
    lines = response.text.strip().splitlines()
    assert lines[0].startswith("customer_id,churn_probability")
    spend = sum(float(line.split(",")[3]) for line in lines[1:])
    assert spend <= 300


def test_drift_page_shows_the_latest_memo(client: TestClient, reports: Path) -> None:
    assert "No memo yet" in client.get("/drift").text

    memo = Memo(
        week="2026-12-07",
        action="watch",
        headline="1 of 19 inputs shifted this week. Recommendation: watch.",
        paragraphs=["The largest shifts: contract: share rose."],
        shifted=[
            {"column": "contract", "change": "share rose", "score": "0.139", "threshold": "0.100"}
        ],
    )
    (reports / "drift-2026-12-07.json").write_text(json.dumps({"memo": asdict(memo)}))

    page = client.get("/drift").text
    assert "ACTION: WATCH" in page
    assert "0.139" in page
