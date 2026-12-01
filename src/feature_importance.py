"""
Feature importance and explainability module.
"""

import logging
import os

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import FEATURE_IMPORTANCE_CSV, REPORTS_DIR
from src.preprocessing import get_feature_names_out

logger = logging.getLogger(__name__)


def get_lr_coefficients(pipeline) -> pd.DataFrame:
    """Extract Linear Regression coefficients as a tidy DataFrame."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["classifier"]
    feature_names = get_feature_names_out(preprocessor)
    coefs = model.coef_

    df = pd.DataFrame(
        {"Feature": feature_names, "Coefficient": coefs}
    ).sort_values("Coefficient", key=abs, ascending=False).reset_index(drop=True)
    return df


def get_dt_feature_importance(pipeline) -> pd.DataFrame:
    """Extract Decision Tree feature importance as a tidy DataFrame."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["classifier"]
    feature_names = get_feature_names_out(preprocessor)
    importances = model.feature_importances_

    df = pd.DataFrame(
        {"Feature": feature_names, "Importance": importances}
    ).sort_values("Importance", ascending=False).reset_index(drop=True)
    return df


def get_rf_feature_importance(pipeline) -> pd.DataFrame:
    """Extract Random Forest feature importance as a tidy DataFrame."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["classifier"]
    feature_names = get_feature_names_out(preprocessor)
    importances = model.feature_importances_

    df = pd.DataFrame(
        {"Feature": feature_names, "Importance": importances}
    ).sort_values("Importance", ascending=False).reset_index(drop=True)
    return df


def top_n_features(df: pd.DataFrame, n: int = 10, value_col: str = "Importance") -> pd.DataFrame:
    """Return the top-n rows of an importance DataFrame."""
    return df.head(n).copy()


def save_feature_importance(df: pd.DataFrame, model_name: str):
    """Save feature importance to the reports directory."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    path = os.path.join(REPORTS_DIR, f"feature_importance_{model_name.replace(' ', '_').lower()}.csv")
    df.to_csv(path, index=False)
    logger.info("Feature importance saved to %s", path)
    return path


def get_shap_values(pipeline, X_sample, model_name: str):
    """
    Attempt SHAP explanation for Decision Tree or Random Forest.
    Returns (shap_values, explainer) or (None, None) if unavailable.
    """
    try:
        import shap  # optional dependency
        preprocessor = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["classifier"]
        X_transformed = preprocessor.transform(X_sample)
        feature_names = get_feature_names_out(preprocessor)

        if model_name in ("Decision Tree", "Random Forest"):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_transformed)
            # For binary classification, shap_values is a list; take class 1
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            return shap_values, explainer, feature_names
    except Exception as e:
        logger.warning("SHAP unavailable: %s", e)
    return None, None, []


def business_interpretation(feature_name: str, value: float, model_name: str = "") -> str:
    """
    Return a plain-English interpretation of a feature's influence.
    Only makes concrete claims when the data supports it.
    """
    hints = {
        "tenure": "Customers with shorter tenures may have higher churn risk.",
        "MonthlyCharges": "Higher monthly charges could be associated with churn if customers perceive low value.",
        "TotalCharges": "Total charges reflect cumulative spend and are correlated with tenure.",
        "Contract_Two year": "Two-year contract holders tend to have lower churn rates.",
        "Contract_One year": "One-year contracts generally show lower churn than month-to-month.",
        "PaymentMethod_Electronic check": "Electronic check payers may show higher churn in some datasets.",
        "InternetService_Fiber optic": "Fiber-optic customers sometimes show elevated churn.",
        "TechSupport_Yes": "Access to tech support may reduce churn risk.",
        "OnlineSecurity_Yes": "Online security subscribers tend to have lower churn rates.",
    }
    for key, hint in hints.items():
        if key.lower() in feature_name.lower():
            direction = "positively" if value > 0 else "negatively"
            return f"{hint} (This feature correlates {direction} with churn in this model.)"
    direction = "positively" if value > 0 else "negatively"
    return f"Feature '{feature_name}' correlates {direction} with churn prediction."
