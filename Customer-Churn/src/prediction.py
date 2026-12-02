"""
Individual customer churn prediction module.
Supports both legacy pipelines and advanced imbalanced-learn/sklearn classifiers
with validation-optimized probability thresholds.
"""

import logging
import os

import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    RISK_HIGH_THRESHOLD,
    RISK_LOW_THRESHOLD,
)
from src.preprocessing import preprocess_single_input

logger = logging.getLogger(__name__)


def classify_risk(score: float) -> str:
    """Classify churn score into a risk category."""
    if score < RISK_LOW_THRESHOLD:
        return "Low Risk"
    elif score <= RISK_HIGH_THRESHOLD:
        return "Medium Risk"
    return "High Risk"


def predict_single(
    pipeline,
    model_name: str,
    input_dict: dict,
    preprocessor,
    threshold: float = 0.50,
) -> dict:
    """
    Generate a churn prediction for a single customer.

    Parameters
    ----------
    pipeline     : trained sklearn or imblearn Pipeline
    model_name   : model display name
    input_dict   : dict of raw customer feature values
    preprocessor : fitted ColumnTransformer
    threshold    : classification probability threshold (default 0.50)

    Returns
    -------
    dict with keys: churn_status, churn_score, churn_score_pct, risk_category,
                    model_name, score_label, threshold
    """
    X = preprocess_single_input(input_dict, preprocessor)
    classifier = pipeline.named_steps["classifier"]

    if model_name == "Linear Regression":
        raw = classifier.predict(X)[0]
        churn_score = float(np.clip(raw, 0, 1))
        churn_status = "Churn" if churn_score >= threshold else "Retained"
        score_label = "Regression Score (not a calibrated probability)"
    else:
        churn_score = float(classifier.predict_proba(X)[0][1])
        churn_status = "Churn" if churn_score >= threshold else "Retained"
        score_label = "Churn Probability"

    risk_category = classify_risk(churn_score)

    return {
        "churn_status": churn_status,
        "churn_score": churn_score,
        "churn_score_pct": round(churn_score * 100, 2),
        "risk_category": risk_category,
        "model_name": model_name,
        "score_label": score_label,
        "threshold": float(threshold),
    }


def predict_all_models(
    pipelines: dict,
    input_dict: dict,
    preprocessor,
) -> dict:
    """
    Run prediction using all provided models.

    Returns
    -------
    dict mapping model_name -> prediction_dict
    """
    results = {}
    for model_name, pipeline in pipelines.items():
        try:
            results[model_name] = predict_single(
                pipeline, model_name, input_dict, preprocessor
            )
        except Exception as e:
            logger.error("Prediction failed for %s: %s", model_name, e)
            results[model_name] = {"error": str(e)}
    return results


def validate_input(input_dict: dict) -> tuple[bool, list[str]]:
    """
    Validate a customer input dictionary.

    Returns (is_valid, list_of_error_messages).
    """
    errors = []
    from config import NUMERICAL_FEATURES, CATEGORICAL_FEATURES

    for col in NUMERICAL_FEATURES:
        val = input_dict.get(col)
        if val is None or str(val).strip() == "":
            errors.append(f"'{col}' is required.")
        else:
            try:
                v = float(val)
                if v < 0:
                    errors.append(f"'{col}' must be non-negative.")
            except (ValueError, TypeError):
                errors.append(f"'{col}' must be a numeric value.")

    for col in CATEGORICAL_FEATURES:
        val = input_dict.get(col)
        if val is None or str(val).strip() == "":
            errors.append(f"'{col}' is required.")

    return len(errors) == 0, errors
