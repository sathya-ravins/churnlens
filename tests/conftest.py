from pathlib import Path

import pandas as pd
import pytest

from churnlens.data import DEFAULT_RAW_PATH, load_customers

RAW_ROW = {
    "customerID": "7590-VHVEG",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": "29.85",
    "Churn": "No",
}


@pytest.fixture
def raw_rows() -> pd.DataFrame:
    second = RAW_ROW | {
        "customerID": "5575-GNVDE",
        "tenure": 34,
        "MonthlyCharges": 56.95,
        "TotalCharges": "1889.5",
        "Contract": "One year",
        "Churn": "Yes",
    }
    new_customer = RAW_ROW | {"customerID": "4472-LVYGI", "tenure": 0, "TotalCharges": " "}
    return pd.DataFrame([RAW_ROW, second, new_customer])


@pytest.fixture(scope="session")
def customers() -> pd.DataFrame:
    """The full public dataset; CI downloads it with tools/fetch_data.py."""
    path = Path(DEFAULT_RAW_PATH)
    if not path.exists():
        pytest.skip("run `make data` to download the dataset")
    return load_customers(path)
