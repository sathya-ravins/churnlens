"""Loading and validating the customer table.

The source is IBM's public Telco Customer Churn sample (7,043 customers, one snapshot,
no dates). Column names are converted to snake_case once here, so every other module
uses the same names.
"""

from pathlib import Path

import pandas as pd
import pandera.pandas as pa

RAW_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
RAW_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
DEFAULT_RAW_PATH = Path("data/raw/telco-churn.csv")

TARGET = "churned"
ID_COLUMN = "customer_id"

_RENAMES = {
    "customerID": ID_COLUMN,
    "gender": "gender",
    "SeniorCitizen": "senior_citizen",
    "Partner": "has_partner",
    "Dependents": "has_dependents",
    "tenure": "tenure_months",
    "PhoneService": "phone_service",
    "MultipleLines": "multiple_lines",
    "InternetService": "internet_service",
    "OnlineSecurity": "online_security",
    "OnlineBackup": "online_backup",
    "DeviceProtection": "device_protection",
    "TechSupport": "tech_support",
    "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_movies",
    "Contract": "contract",
    "PaperlessBilling": "paperless_billing",
    "PaymentMethod": "payment_method",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
    "Churn": TARGET,
}

YES_NO = ["Yes", "No"]
INTERNET_ADDON = ["Yes", "No", "No internet service"]

CATEGORIES: dict[str, list[str]] = {
    "gender": ["Female", "Male"],
    "has_partner": YES_NO,
    "has_dependents": YES_NO,
    "phone_service": YES_NO,
    "multiple_lines": ["Yes", "No", "No phone service"],
    "internet_service": ["DSL", "Fiber optic", "No"],
    "online_security": INTERNET_ADDON,
    "online_backup": INTERNET_ADDON,
    "device_protection": INTERNET_ADDON,
    "tech_support": INTERNET_ADDON,
    "streaming_tv": INTERNET_ADDON,
    "streaming_movies": INTERNET_ADDON,
    "contract": ["Month-to-month", "One year", "Two year"],
    "paperless_billing": YES_NO,
    "payment_method": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}
NUMERIC_COLUMNS = ["senior_citizen", "tenure_months", "monthly_charges", "total_charges"]
FEATURE_COLUMNS = list(CATEGORIES) + NUMERIC_COLUMNS

# Billing can lag a month behind the plan price and plans change mid-contract, so the
# lifetime total is only checked loosely against tenure x monthly price.
_TOTAL_CHARGES_SLACK = 1.6


def _total_charges_consistent(frame: pd.DataFrame) -> pd.Series:
    upper = (frame["tenure_months"] + 1) * frame["monthly_charges"] * _TOTAL_CHARGES_SLACK
    known = frame["total_charges"].notna()
    return ~known | (frame["total_charges"] <= upper)


def _total_charges_missing_only_for_new(frame: pd.DataFrame) -> pd.Series:
    # A customer in their first month has not been billed yet; anyone else must have a total.
    return frame["total_charges"].notna() | (frame["tenure_months"] == 0)


def _feature_columns() -> dict[str, pa.Column]:
    columns: dict[str, pa.Column] = {
        ID_COLUMN: pa.Column(str, unique=True, checks=pa.Check.str_matches(r"^\d{4}-[A-Z]{5}$")),
        "senior_citizen": pa.Column(int, pa.Check.isin([0, 1])),
        "tenure_months": pa.Column(int, pa.Check.in_range(0, 120)),
        "monthly_charges": pa.Column(float, pa.Check.in_range(0, 500, include_min=False)),
        "total_charges": pa.Column(float, pa.Check.ge(0), nullable=True),
    }
    for name, allowed in CATEGORIES.items():
        columns[name] = pa.Column(str, pa.Check.isin(allowed))
    return columns


_FRAME_CHECKS = [
    pa.Check(_total_charges_consistent, error="total_charges far above tenure x price"),
    pa.Check(_total_charges_missing_only_for_new, error="total_charges missing for tenure > 0"),
]

# Scoring batches have no label; training data has one.
customer_schema = pa.DataFrameSchema(_feature_columns(), checks=_FRAME_CHECKS, strict=True)
labelled_schema = customer_schema.add_columns({TARGET: pa.Column(int, pa.Check.isin([0, 1]))})


def parse_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename columns, fix types and validate a frame in the source CSV's layout."""
    frame = raw.rename(columns=_RENAMES)
    # The source writes a single space for customers who have not been billed yet.
    frame["total_charges"] = pd.to_numeric(
        frame["total_charges"].astype(str).str.strip().replace("", None), errors="raise"
    ).astype(float)
    frame["monthly_charges"] = frame["monthly_charges"].astype(float)
    if TARGET in frame:
        frame[TARGET] = frame[TARGET].map({"Yes": 1, "No": 0})
        return labelled_schema.validate(frame, lazy=True)
    return customer_schema.validate(frame, lazy=True)


def local_copy(location: str) -> Path:
    """A local path for a file given as a path or as any URI MLflow can fetch (s3://...).

    The service and the drift job read their inputs this way, so the same code runs on
    a laptop and in AWS, where the files live in the artifact bucket.
    """
    if "://" not in location:
        return Path(location)
    import mlflow  # only needed for remote files; keeps the data module light

    return Path(mlflow.artifacts.download_artifacts(artifact_uri=location))


def load_customers(path: Path = DEFAULT_RAW_PATH) -> pd.DataFrame:
    """Read the raw CSV. Raises pandera's SchemaErrors listing every failed check."""
    raw = pd.read_csv(path, dtype={"TotalCharges": str, "customerID": str})
    return parse_raw(raw)
