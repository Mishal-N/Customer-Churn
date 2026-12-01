"""
Tests for model training, evaluation, and persistence.
Run with: python -m pytest tests/ -v
"""

import os
import sys
import json
import tempfile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture
def prep_data():
    """Prepare a small dataset for fast testing."""
    from tests.test_data import sample_df as _sample_df  # noqa – reuse fixture
    # Build it directly
    rng = np.random.default_rng(99)
    n = 200
    df = pd.DataFrame({
        "customerID": [f"C{i}" for i in range(n)],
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
             "Bank transfer (automatic)", "Credit card (automatic)"], n),
        "MonthlyCharges": rng.uniform(20, 120, n),
        "TotalCharges": rng.uniform(0, 8000, n),
        "Churn": rng.choice(["Yes", "No"], n, p=[0.26, 0.74]),
    })
    from src.preprocessing import prepare_data
    return prepare_data(df)


# ── Training tests ────────────────────────────────────────────────────────────

def test_linear_regression_trains(prep_data, tmp_path, monkeypatch):
    monkeypatch.setattr("config.LR_MODEL_PATH", str(tmp_path / "lr.pkl"))
    from src.train_models import train_linear_regression
    from src.preprocessing import build_preprocessor
    preprocessor = build_preprocessor()
    preprocessor.fit(prep_data["X_train"])
    pipeline, cv_scores, coefs = train_linear_regression(
        prep_data["X_train"], prep_data["y_train"], preprocessor
    )
    assert pipeline is not None
    assert len(cv_scores) > 0
    assert isinstance(coefs, dict)
    assert len(coefs) > 0


def test_decision_tree_trains(prep_data, tmp_path, monkeypatch):
    monkeypatch.setattr("config.DT_MODEL_PATH", str(tmp_path / "dt.pkl"))
    monkeypatch.setattr("config.DT_PARAM_GRID", {
        "classifier__max_depth": [3],
        "classifier__min_samples_split": [2],
        "classifier__min_samples_leaf": [1],
        "classifier__criterion": ["gini"],
    })
    from src.train_models import train_decision_tree
    from src.preprocessing import build_preprocessor
    preprocessor = build_preprocessor()
    preprocessor.fit(prep_data["X_train"])
    pipeline, cv_scores, params = train_decision_tree(
        prep_data["X_train"], prep_data["y_train"], preprocessor, tune=True
    )
    assert pipeline is not None
    # Should be able to predict
    preds = pipeline.predict(prep_data["X_test"])
    assert len(preds) == len(prep_data["X_test"])


def test_random_forest_trains(prep_data, tmp_path, monkeypatch):
    monkeypatch.setattr("config.RF_MODEL_PATH", str(tmp_path / "rf.pkl"))
    monkeypatch.setattr("config.RF_PARAM_GRID", {
        "classifier__n_estimators": [10],
        "classifier__max_depth": [5],
        "classifier__min_samples_split": [2],
        "classifier__min_samples_leaf": [1],
    })
    from src.train_models import train_random_forest
    from src.preprocessing import build_preprocessor
    preprocessor = build_preprocessor()
    preprocessor.fit(prep_data["X_train"])
    pipeline, cv_scores, params = train_random_forest(
        prep_data["X_train"], prep_data["y_train"], preprocessor, tune=True
    )
    assert pipeline is not None
    proba = pipeline.predict_proba(prep_data["X_test"])
    assert proba.shape[1] == 2
    assert np.allclose(proba.sum(axis=1), 1.0)


# ── Evaluation tests ──────────────────────────────────────────────────────────

def test_evaluate_single_model(prep_data, tmp_path, monkeypatch):
    monkeypatch.setattr("config.RF_MODEL_PATH", str(tmp_path / "rf.pkl"))
    monkeypatch.setattr("config.RF_PARAM_GRID", {
        "classifier__n_estimators": [10],
        "classifier__max_depth": [3],
        "classifier__min_samples_split": [2],
        "classifier__min_samples_leaf": [1],
    })
    from src.train_models import train_random_forest
    from src.preprocessing import build_preprocessor
    from src.evaluate_models import evaluate_single_model

    preprocessor = build_preprocessor()
    preprocessor.fit(prep_data["X_train"])
    pipeline, _, _ = train_random_forest(
        prep_data["X_train"], prep_data["y_train"], preprocessor, tune=False
    )
    result = evaluate_single_model(pipeline, prep_data["X_test"], prep_data["y_test"], "Random Forest")
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        assert metric in result, f"{metric} missing from evaluation"
        assert 0.0 <= result[metric] <= 1.0, f"{metric} out of range: {result[metric]}"


# ── Prediction tests ──────────────────────────────────────────────────────────

def test_predict_single(prep_data, tmp_path, monkeypatch):
    monkeypatch.setattr("config.RF_MODEL_PATH", str(tmp_path / "rf2.pkl"))
    monkeypatch.setattr("config.RF_PARAM_GRID", {
        "classifier__n_estimators": [10],
        "classifier__max_depth": [3],
        "classifier__min_samples_split": [2],
        "classifier__min_samples_leaf": [1],
    })
    from src.train_models import train_random_forest
    from src.preprocessing import build_preprocessor
    from src.prediction import predict_single

    preprocessor = build_preprocessor()
    preprocessor.fit(prep_data["X_train"])
    pipeline, _, _ = train_random_forest(
        prep_data["X_train"], prep_data["y_train"], preprocessor, tune=False
    )

    input_dict = {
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
    result = predict_single(pipeline, "Random Forest", input_dict, preprocessor)
    assert result["churn_status"] in ("Churn", "Retained")
    assert 0.0 <= result["churn_score"] <= 1.0
    assert result["risk_category"] in ("Low Risk", "Medium Risk", "High Risk")


def test_risk_classification():
    from src.prediction import classify_risk
    assert classify_risk(0.1) == "Low Risk"
    assert classify_risk(0.45) == "Medium Risk"
    assert classify_risk(0.85) == "High Risk"


# ── Database tests ────────────────────────────────────────────────────────────

def test_database_insert_and_retrieve(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test_churn.db")
    monkeypatch.setattr("config.DATABASE_PATH", db_path)
    monkeypatch.setattr("src.database.DATABASE_PATH", db_path)

    from src.database import initialise_database, insert_prediction, get_all_predictions

    initialise_database()
    row_id = insert_prediction("C001", "Random Forest", "Churn", 0.78, "High Risk")
    assert row_id >= 1

    df = get_all_predictions()
    assert len(df) >= 1
    assert df.iloc[0]["customer_id"] == "C001"


def test_database_delete(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test_del.db")
    monkeypatch.setattr("config.DATABASE_PATH", db_path)
    monkeypatch.setattr("src.database.DATABASE_PATH", db_path)

    from src.database import initialise_database, insert_prediction, delete_prediction, get_prediction_count

    initialise_database()
    row_id = insert_prediction("C002", "Decision Tree", "Retained", 0.2, "Low Risk")
    before = get_prediction_count()
    delete_prediction(row_id)
    after = get_prediction_count()
    assert after == before - 1
