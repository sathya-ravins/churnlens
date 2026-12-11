"""FastAPI service: a JSON scoring API and the HTMX terminal for the customer book.

    uvicorn churnlens.serving:app_from_env --factory

The "book" is the set of current customers the UI ranks. Locally it is the public CSV
with the churn label removed; in the cloud it would be the latest customer snapshot.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlencode

import mlflow
import pandas as pd
import pandera.errors
from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sklearn.pipeline import Pipeline

from churnlens.data import DEFAULT_RAW_PATH, ID_COLUMN, customer_schema, parse_raw
from churnlens.drift import latest_memo
from churnlens.explain import Explainer, Reason
from churnlens.planner import OfferTerms, Plan, plan_by_risk, plan_contacts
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


class PlanRequest(BaseModel):
    budget: float = 5000.0
    discount: float = 0.20
    discount_months: int = 3
    contact_cost: float = 2.0
    save_rate: float = 0.30
    horizon_months: int = 12

    def terms(self) -> OfferTerms:
        try:
            return OfferTerms(**self.model_dump())
        except ValueError as error:
            raise HTTPException(422, str(error)) from error


class PlanSummary(BaseModel):
    contacts: int
    candidates: int
    spend: float
    expected_saved: float
    expected_net: float
    optimal: bool

    @classmethod
    def of(cls, plan: Plan) -> "PlanSummary":
        return cls(
            contacts=len(plan.contacts),
            candidates=plan.candidates,
            spend=round(plan.spend, 2),
            expected_saved=round(plan.expected_saved, 2),
            expected_net=round(plan.expected_net, 2),
            optimal=plan.optimal,
        )


class PlanResponse(BaseModel):
    optimised: PlanSummary
    by_risk: PlanSummary
    customer_ids: list[str]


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


def create_app(
    model: Pipeline, book: pd.DataFrame, model_label: str, reports: Path = Path("reports")
) -> FastAPI:
    """Build the app around an already-loaded model and an unlabelled customer book.
    reports is the folder the weekly drift job writes its memos to."""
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

    def run_plans(request: PlanRequest) -> tuple[OfferTerms, Plan, Plan]:
        terms = request.terms()
        book_rows = scored.customers.reset_index(drop=True)
        probability = scored.churn_probability.reset_index(drop=True)
        return (
            terms,
            plan_contacts(book_rows, probability, terms),
            plan_by_risk(book_rows, probability, terms),
        )

    @app.post("/api/plan")
    def plan_api(request: PlanRequest) -> PlanResponse:
        _, optimised, by_risk = run_plans(request)
        return PlanResponse(
            optimised=PlanSummary.of(optimised),
            by_risk=PlanSummary.of(by_risk),
            customer_ids=optimised.contacts[ID_COLUMN].tolist(),
        )

    @app.get("/planner.csv", response_class=PlainTextResponse)
    def plan_csv(request: Annotated[PlanRequest, Query()]) -> PlainTextResponse:
        _, optimised, _ = run_plans(request)
        body = optimised.contacts.round(4).to_csv(index=False)
        headers = {"Content-Disposition": 'attachment; filename="contact-list.csv"'}
        return PlainTextResponse(body, media_type="text/csv", headers=headers)

    def plan_context(request: PlanRequest) -> dict[str, Any]:
        terms, optimised, by_risk = run_plans(request)
        return {
            "terms": terms,
            "csv_query": urlencode(request.model_dump()),
            "plan": optimised,
            "by_risk": by_risk,
            "contacts": optimised.contacts.head(200),
            "model_label": model_label,
        }

    @app.get("/planner", response_class=HTMLResponse)
    def planner_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "planner.html", plan_context(PlanRequest()))

    @app.post("/planner", response_class=HTMLResponse)
    def planner_update(request: Request, form: Annotated[PlanRequest, Form()]) -> HTMLResponse:
        return templates.TemplateResponse(request, "_plan.html", plan_context(form))

    @app.get("/drift", response_class=HTMLResponse)
    def drift_page(request: Request) -> HTMLResponse:
        context = {"memo": latest_memo(reports), "model_label": model_label}
        return templates.TemplateResponse(request, "drift.html", context)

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
    reports = Path(os.environ.get("CHURNLENS_REPORTS", "reports"))
    return create_app(model, book, model_label=f"churnlens v{version}", reports=reports)
