"""FastAPI service: a JSON scoring API and the HTMX terminal for the customer book.

    uvicorn churnlens.serving:app_from_env --factory

The "book" is the set of current customers the UI ranks. Locally it is the public CSV
with the churn label removed; in the cloud it would be the latest customer snapshot.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import mlflow
import pandas as pd
import pandera.errors
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sklearn.pipeline import Pipeline

from churnlens.data import DEFAULT_RAW_PATH, ID_COLUMN, customer_schema, parse_raw
from churnlens.explain import Explainer, Reason
from churnlens.train import CHAMPION, DEFAULT_TRACKING_URI, MODEL_NAME, champion_uri

PACKAGE_DIR = Path(__file__).parent
MAX_BATCH = 1000


@dataclass
class ScoredBook:
    customers: pd.DataFrame
    churn_probability: pd.Series

    @classmethod
    def score(cls, model: Pipeline, customers: pd.DataFrame) -> "ScoredBook":
        indexed = customers.set_index(ID_COLUMN, drop=False)
        probability = model.predict_proba(indexed.drop(columns=[ID_COLUMN]))[:, 1]
        return cls(indexed, pd.Series(probability, index=indexed.index, name="churn_probability"))

    def ranked(self, contract: str | None, limit: int) -> pd.DataFrame:
        view = self.customers.assign(churn_probability=self.churn_probability)
        if contract:
            view = view[view["contract"] == contract]
        return view.sort_values("churn_probability", ascending=False).head(limit)


class ScoreRequest(BaseModel):
    customers: list[dict[str, Any]]


class ReasonOut(BaseModel):
    feature: str
    value: str
    log_odds: float


class CustomerScore(BaseModel):
    customer_id: str
    churn_probability: float
    reasons: list[ReasonOut]


class ScoreResponse(BaseModel):
    model: str
    scores: list[CustomerScore]


def _schema_problems(error: pandera.errors.SchemaErrors) -> list[dict[str, str]]:
    cases = error.failure_cases[["column", "check", "failure_case"]].head(20)
    return [{key: str(value) for key, value in row.items()} for row in cases.to_dict("records")]


def _reasons_out(reasons: list[Reason]) -> list[ReasonOut]:
    return [ReasonOut(feature=r.feature, value=r.value, log_odds=r.log_odds) for r in reasons]


def create_app(model: Pipeline, book: pd.DataFrame, model_label: str) -> FastAPI:
    """Build the app around an already-loaded model and an unlabelled customer book."""
    app = FastAPI(title="churnlens", docs_url="/api/docs", redoc_url=None)
    app.mount("/static", StaticFiles(directory=PACKAGE_DIR / "static"), name="static")
    templates = Jinja2Templates(directory=PACKAGE_DIR / "templates")
    scored = ScoredBook.score(model, book)
    explainer = Explainer(model, book.drop(columns=[ID_COLUMN]))
    app.state.model = model
    app.state.book = scored
    app.state.explainer = explainer

    @app.get("/healthz")
    def health() -> dict[str, str | int]:
        return {"status": "ok", "model": model_label, "customers": len(scored.customers)}

    @app.post("/api/score")
    def score(request: ScoreRequest) -> ScoreResponse:
        if not request.customers:
            raise HTTPException(422, "send at least one customer")
        if len(request.customers) > MAX_BATCH:
            raise HTTPException(413, f"at most {MAX_BATCH} customers per request")
        try:
            frame = customer_schema.validate(pd.DataFrame(request.customers), lazy=True)
        except pandera.errors.SchemaErrors as error:
            raise HTTPException(422, {"schema_errors": _schema_problems(error)}) from error
        features = frame.drop(columns=[ID_COLUMN])
        probability = model.predict_proba(features)[:, 1]
        reasons = explainer.top_reasons(features)
        return ScoreResponse(
            model=model_label,
            scores=[
                CustomerScore(
                    customer_id=customer_id,
                    churn_probability=float(p),
                    reasons=_reasons_out(customer_reasons),
                )
                for customer_id, p, customer_reasons in zip(
                    frame[ID_COLUMN], probability, reasons, strict=True
                )
            ],
        )

    @app.get("/", response_class=HTMLResponse)
    def book_page(
        request: Request,
        contract: str | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> HTMLResponse:
        rows = scored.ranked(contract, limit)
        context = {
            "rows": rows,
            "contract": contract or "",
            "limit": limit,
            "model_label": model_label,
            "book_size": len(scored.customers),
            "mean_probability": float(scored.churn_probability.mean()),
        }
        # An HTMX filter request swaps only the table body.
        template = "_book_rows.html" if request.headers.get("HX-Request") else "book.html"
        return templates.TemplateResponse(request, template, context)

    @app.get("/customers/{customer_id}", response_class=HTMLResponse)
    def customer_detail(request: Request, customer_id: str) -> HTMLResponse:
        if customer_id not in scored.customers.index:
            raise HTTPException(404, "unknown customer")
        customer = scored.customers.loc[[customer_id]]
        contributions = explainer.contributions(customer.drop(columns=[ID_COLUMN])).iloc[0]
        ordered = contributions.reindex(contributions.abs().sort_values(ascending=False).index)
        return templates.TemplateResponse(
            request,
            "_customer.html",
            {
                "customer": customer.iloc[0],
                "probability": float(scored.churn_probability[customer_id]),
                "contributions": ordered,
            },
        )

    return app


def load_book(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype={"TotalCharges": str, "customerID": str})
    # The book is what serving sees in production, where the outcome is not known yet.
    return parse_raw(raw.drop(columns=["Churn"], errors="ignore"))


def app_from_env() -> FastAPI:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    model = mlflow.sklearn.load_model(champion_uri())
    book = load_book(Path(os.environ.get("CHURNLENS_BOOK", str(DEFAULT_RAW_PATH))))
    version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION).version
    return create_app(model, book, model_label=f"churnlens v{version}")
