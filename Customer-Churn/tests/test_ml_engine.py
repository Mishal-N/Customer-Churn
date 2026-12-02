"""
Tests for the advanced multi-model classification engine, imbalance handling,
validation-only threshold optimization, and automatic best model selection.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture
def synthetic_prep():
    rng = np.random.default_rng(123)
    n = 180
    df = pd.DataFrame({
        "customerID": [f"M{i}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.choice(["0", "1"], n),
        "Partner": rng.choice(["Yes", "No"], n),
        "Dependents": rng.choice(["Yes", "No"], n),
        "tenure": rng.integers(1, 72, n).astype(float),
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
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n
        ),
        "MonthlyCharges": rng.uniform(20, 115, n),
        "TotalCharges": rng.uniform(50, 7000, n),
        "Churn": rng.choice(["Yes", "No"], n, p=[0.30, 0.70]),
    })
    from src.preprocessing import prepare_data
    return prepare_data(df)


def test_available_algorithms_registry():
    from src.ml_engine import get_available_algorithms
    algos = get_available_algorithms()
    assert len(algos) == 9
    for core in ["Logistic Regression", "Random Forest", "Gradient Boosting", "Decision Tree", "Support Vector Machine", "Extra Trees"]:
        assert algos[core]["available"] is True


def test_threshold_optimization_oof():
    from src.ml_engine import optimize_threshold_oof
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y_proba = np.array([0.85, 0.42, 0.39, 0.70, 0.35, 0.10, 0.20, 0.15])
    res = optimize_threshold_oof(y_true, y_proba)
    assert res["optimized_val_f1"] >= res["default_val_f1"]
    assert 0.15 <= res["optimized_threshold"] <= 0.85
    assert len(res["threshold_curve"]) > 5


def test_imbalance_strategy_comparison(synthetic_prep):
    from src.ml_engine import compare_imbalance_strategies
    df_imb = compare_imbalance_strategies(
        synthetic_prep["X_train"], synthetic_prep["y_train"], algorithm="Decision Tree"
    )
    assert not df_imb.empty
    assert "Class Weights" in df_imb["Strategy"].values
    assert (df_imb["CV F1 Mean"] >= 0).all()


def test_train_and_auto_select_suite(synthetic_prep, tmp_path, monkeypatch):
    import src.ml_engine as eng
    monkeypatch.setattr(eng, "CLASSIFIERS_DIR", str(tmp_path / "classifiers"))
    monkeypatch.setattr(eng, "BEST_MODEL_PATH", str(tmp_path / "best_model.pkl"))
    monkeypatch.setattr(eng, "ADVANCED_METRICS_PATH", str(tmp_path / "advanced_metrics.json"))
    monkeypatch.setattr(eng, "MODEL_CONFIG_PATH", str(tmp_path / "model_config.json"))
    monkeypatch.setattr("config.DT_MODEL_PATH", str(tmp_path / "dt.pkl"))
    monkeypatch.setattr("config.RF_MODEL_PATH", str(tmp_path / "rf.pkl"))
    monkeypatch.setattr("config.PIPELINE_PATH", str(tmp_path / "pre.pkl"))
    monkeypatch.setattr("src.preprocessing.PIPELINE_PATH", str(tmp_path / "pre.pkl"))

    payload = eng.train_and_evaluate_suite(
        synthetic_prep["X_train"],
        synthetic_prep["y_train"],
        synthetic_prep["X_test"],
        synthetic_prep["y_test"],
        algorithms=["Logistic Regression", "Decision Tree"],
        imbalance_strategy="Class Weights",
        tune=False,
    )
    assert payload["best_model"] in ("Logistic Regression", "Decision Tree")
    assert os.path.exists(eng.BEST_MODEL_PATH)
    assert os.path.exists(eng.ADVANCED_METRICS_PATH)
    assert os.path.exists(eng.MODEL_CONFIG_PATH)
    for m_name, entry in payload["models"].items():
        assert 0.0 <= entry["f1"] <= 1.0
        assert 0.0 <= entry["roc_auc"] <= 1.0
        assert 0.15 <= entry["optimized_threshold"] <= 0.85
