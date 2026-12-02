"""
Tests for data loading and preprocessing.
Run with: python -m pytest tests/ -v
"""

import os
import sys
import io
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    """Minimal valid dataframe mimicking the Telco dataset."""
    n = 100
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "customerID": [f"C{i:04d}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.choice(["0", "1"], n),
        "Partner": rng.choice(["Yes", "No"], n),
        "Dependents": rng.choice(["Yes", "No"], n),
        "tenure": rng.integers(0, 72, n).astype(float),
        "PhoneService": rng.choice(["Yes", "No"], n),
        "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], n),
        "OnlineBackup": rng.choice(["Yes", "No", "No internet service"], n),
        "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], n),
        "TechSupport": rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingTV": rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingMovies": rng.choice(["Yes", "No", "No internet service"], n),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling": rng.choice(["Yes", "No"], n),
        "PaymentMethod": rng.choice(
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"], n
        ),
        "MonthlyCharges": rng.uniform(20, 120, n),
        "TotalCharges": rng.uniform(0, 8000, n),
        "Churn": rng.choice(["Yes", "No"], n, p=[0.26, 0.74]),
    })
    return df


# ── Data loader tests ─────────────────────────────────────────────────────────

def test_coerce_types_total_charges(sample_df):
    from src.data_loader import _coerce_types
    sample_df["TotalCharges"] = sample_df["TotalCharges"].astype(str)
    df = _coerce_types(sample_df)
    assert pd.api.types.is_float_dtype(df["TotalCharges"]), "TotalCharges should be float"


def test_validate_columns_valid(sample_df):
    from src.data_loader import _validate_columns
    valid, missing = _validate_columns(sample_df)
    assert valid, f"Expected valid dataset; missing: {missing}"


def test_validate_columns_missing(sample_df):
    from src.data_loader import _validate_columns
    df_bad = sample_df.drop(columns=["tenure", "MonthlyCharges"])
    valid, missing = _validate_columns(df_bad)
    assert not valid
    assert "tenure" in missing
    assert "MonthlyCharges" in missing


def test_load_from_upload_bad_extension():
    from src.data_loader import load_from_upload

    class FakeFile:
        name = "data.xlsx"
        size = 100

        def read(self):
            return b"fake"

    with pytest.raises(ValueError, match="Only CSV"):
        load_from_upload(FakeFile())


def test_dataset_info(sample_df):
    from src.data_loader import get_dataset_info
    info = get_dataset_info(sample_df)
    assert info["n_rows"] == 100
    assert "churn_rate" in info


# ── Preprocessing tests ───────────────────────────────────────────────────────

def test_prepare_data_shape(sample_df):
    from src.preprocessing import prepare_data
    prep = prepare_data(sample_df)
    assert len(prep["X_train"]) + len(prep["X_test"]) == 100
    # 80:20 split
    assert len(prep["X_train"]) >= 79


def test_prepare_data_no_customer_id(sample_df):
    from src.preprocessing import prepare_data
    prep = prepare_data(sample_df)
    assert "customerID" not in prep["X_train"].columns


def test_prepare_data_target_binary(sample_df):
    from src.preprocessing import prepare_data
    prep = prepare_data(sample_df)
    assert set(prep["y_train"].unique()).issubset({0, 1})


def test_prepare_data_missing_target():
    from src.preprocessing import prepare_data
    df_bad = pd.DataFrame({"tenure": [12], "MonthlyCharges": [50], "TotalCharges": [600]})
    with pytest.raises(ValueError, match="Target column"):
        prepare_data(df_bad)


def test_preprocessor_no_data_leakage(sample_df):
    """Ensure the preprocessor is fitted on train only."""
    from src.preprocessing import prepare_data, build_preprocessor
    prep = prepare_data(sample_df)
    preprocessor = build_preprocessor()
    preprocessor.fit(prep["X_train"])
    # Should transform test set without error
    X_test_transformed = preprocessor.transform(prep["X_test"])
    assert X_test_transformed.shape[0] == len(prep["X_test"])


def test_duplicate_removal(sample_df):
    from src.preprocessing import prepare_data
    df_duped = pd.concat([sample_df, sample_df.iloc[:5]], ignore_index=True)
    prep = prepare_data(df_duped)
    # After dedup, total rows should equal or be less than original
    assert len(prep["X_train"]) + len(prep["X_test"]) <= 100


# ── Input validation tests ────────────────────────────────────────────────────

def test_validate_input_valid():
    from src.prediction import validate_input
    good = {
        "gender": "Male", "SeniorCitizen": "0", "Partner": "No",
        "Dependents": "No", "tenure": 12.0, "PhoneService": "Yes",
        "MultipleLines": "No", "InternetService": "DSL",
        "OnlineSecurity": "Yes", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 65.0, "TotalCharges": 780.0,
    }
    valid, errors = validate_input(good)
    assert valid, f"Expected valid input; errors: {errors}"


def test_validate_input_negative_tenure():
    from src.prediction import validate_input
    bad = {
        "gender": "Male", "SeniorCitizen": "0", "Partner": "No",
        "Dependents": "No", "tenure": -5.0, "PhoneService": "Yes",
        "MultipleLines": "No", "InternetService": "DSL",
        "OnlineSecurity": "Yes", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 65.0, "TotalCharges": 780.0,
    }
    valid, errors = validate_input(bad)
    assert not valid


def test_validate_input_missing_field():
    from src.prediction import validate_input
    incomplete = {"gender": "Male"}
    valid, errors = validate_input(incomplete)
    assert not valid
    assert len(errors) > 0
