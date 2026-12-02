"""
Feature importance and explainability module.
Supports coefficients, tree importances, permutation importance, and optional SHAP.
"""

import logging
import os

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import REPORTS_DIR
from src.preprocessing import get_feature_names_out

logger = logging.getLogger(__name__)


def get_lr_coefficients(pipeline) -> pd.DataFrame:
    """Extract Linear or Logistic Regression coefficients as a tidy DataFrame."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["classifier"]
    feature_names = get_feature_names_out(preprocessor)
    coefs = np.asarray(model.coef_).ravel()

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
    return get_dt_feature_importance(pipeline)


def get_model_importance(pipeline, X_eval: pd.DataFrame | None = None, y_eval: pd.Series | None = None) -> tuple[pd.DataFrame, str]:
    """
    Extract feature importance for any classifier pipeline:
    - Uses feature_importances_ for tree ensembles
    - Uses coef_ for linear/logistic/linear-SVM models
    - Falls back to Permutation Importance on X_eval/y_eval (e.g. RBF SVM)
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["classifier"]
    feature_names = get_feature_names_out(preprocessor)

    if hasattr(model, "feature_importances_"):
        df = pd.DataFrame(
            {"Feature": feature_names, "Importance": model.feature_importances_}
        ).sort_values("Importance", ascending=False).reset_index(drop=True)
        return df, "Importance"

    if hasattr(model, "coef_"):
        coefs = np.asarray(model.coef_).ravel()
        df = pd.DataFrame(
            {"Feature": feature_names, "Coefficient": coefs}
        ).sort_values("Coefficient", key=abs, ascending=False).reset_index(drop=True)
        return df, "Coefficient"

    if X_eval is not None and y_eval is not None:
        return compute_permutation_importance(pipeline, X_eval, y_eval), "Importance"

    return pd.DataFrame({"Feature": feature_names, "Importance": np.zeros(len(feature_names))}), "Importance"


def compute_permutation_importance(
    pipeline,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    n_repeats: int = 5,
) -> pd.DataFrame:
    """Compute model-agnostic permutation importance (F1 scoring) on raw evaluation features."""
    res = permutation_importance(
        pipeline,
        X_eval,
        y_eval,
        n_repeats=n_repeats,
        scoring="f1",
        random_state=42,
        n_jobs=1,
    )
    df = pd.DataFrame(
        {
            "Feature": list(X_eval.columns),
            "Importance": res.importances_mean,
            "Std": res.importances_std,
        }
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
    Attempt SHAP explanation for tree-based classifiers when `shap` is installed.
    Returns (shap_values, explainer, feature_names) or (None, None, []) if unavailable.
    """
    try:
        import shap  # optional dependency
        preprocessor = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["classifier"]
        X_transformed = preprocessor.transform(X_sample)
        feature_names = get_feature_names_out(preprocessor)

        if hasattr(model, "tree_") or hasattr(model, "estimators_") or "XGB" in type(model).__name__ or "LGBM" in type(model).__name__:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_transformed)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            return shap_values, explainer, feature_names
    except Exception as e:
        logger.warning("SHAP unavailable: %s", e)
    return None, None, []


def business_interpretation(feature_name: str, value: float, model_name: str = "") -> str:
    """Return a plain-English interpretation of a feature's association with churn."""
    hints = {
        "tenure": "Customers with shorter tenures often exhibit higher churn propensity.",
        "MonthlyCharges": "Higher monthly charges can raise churn sensitivity if perceived value is low.",
        "TotalCharges": "Total charges reflect cumulative account spend and tenure.",
        "Contract_Two year": "Two-year contract holders generally demonstrate stronger retention.",
        "Contract_One year": "One-year contracts typically show lower churn than month-to-month.",
        "PaymentMethod_Electronic check": "Electronic check payers often show elevated churn compared to auto-pay.",
        "InternetService_Fiber optic": "Fiber-optic subscribers can experience higher churn under competitive pricing.",
        "TechSupport_Yes": "Access to technical support is associated with lower churn risk.",
        "OnlineSecurity_Yes": "Online security subscribers tend to remain retained longer.",
    }
    for key, hint in hints.items():
        if key.lower() in feature_name.lower():
            direction = "positively" if value > 0 else "negatively"
            return f"{hint} (Associated {direction} in {model_name or 'this model'}.)"
    direction = "positively" if value > 0 else "negatively"
    return f"Feature '{feature_name}' is associated {direction} with churn prediction."
