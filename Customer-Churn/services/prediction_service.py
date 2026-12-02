"""Prediction service wrapping ML inference, threshold optimization, per-customer explanations, and retention."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.feature_importance import get_model_importance
from src.ml_engine import get_model_threshold, load_classifier, load_model_config
from src.prediction import predict_single
from src.preprocessing import get_feature_names_out, load_preprocessor, preprocess_single_input
from src.recommendations import get_recommendations
from utilities.formatters import clean_feature_label


def _tree_path_contributions(tree_, x_row: np.ndarray) -> np.ndarray:
    """
    Compute exact Saabas path probability contributions for class 1 along a single sklearn tree.
    """
    n_features = x_row.shape[0]
    contribs = np.zeros(n_features, dtype=float)

    node = 0
    while tree_.children_left[node] != tree_.children_right[node]:
        feat = tree_.feature[node]
        thresh = tree_.threshold[node]
        next_node = (
            tree_.children_left[node]
            if x_row[feat] <= thresh
            else tree_.children_right[node]
        )

        parent_vals = tree_.value[node][0]
        child_vals = tree_.value[next_node][0]
        parent_sum = max(float(parent_vals.sum()), 1e-12)
        child_sum = max(float(child_vals.sum()), 1e-12)
        parent_p1 = float(parent_vals[1] / parent_sum) if len(parent_vals) > 1 else 0.0
        child_p1 = float(child_vals[1] / child_sum) if len(child_vals) > 1 else 0.0
        contribs[feat] += child_p1 - parent_p1

        node = next_node
    return contribs


def compute_contributing_factors(
    pipeline: Any,
    model_name: str,
    input_dict: dict[str, Any],
    preprocessor: Any,
    top_n: int = 8,
) -> pd.DataFrame:
    """
    Compute customer-specific feature contributions for the given prediction.
    Supports Linear/Logistic Regression, Decision Tree, Random Forest, Extra Trees,
    and falls back cleanly to local sensitivity / global importances for boosting & SVM.
    """
    X_trans = preprocess_single_input(input_dict, preprocessor)
    x_row = X_trans[0]
    feature_names = get_feature_names_out(preprocessor)
    classifier = pipeline.named_steps["classifier"]

    if hasattr(classifier, "coef_"):
        coefs = np.asarray(classifier.coef_).ravel()
        contribs = coefs * x_row
    elif hasattr(classifier, "tree_"):
        contribs = _tree_path_contributions(classifier.tree_, x_row)
    elif hasattr(classifier, "estimators_") and isinstance(classifier.estimators_, list) and hasattr(classifier.estimators_[0], "tree_"):
        contribs = np.mean(
            [_tree_path_contributions(est.tree_, x_row) for est in classifier.estimators_],
            axis=0,
        )
    elif hasattr(classifier, "predict_proba"):
        # Local single-feature perturbation sensitivity around baseline (0 in scaled/one-hot space)
        base_p = float(classifier.predict_proba(X_trans)[0][1])
        contribs = np.zeros(len(feature_names), dtype=float)
        X_pert = np.repeat(X_trans, len(feature_names), axis=0)
        for idx in range(len(feature_names)):
            X_pert[idx, idx] = 0.0
        pert_probs = classifier.predict_proba(X_pert)[:, 1]
        contribs = base_p - pert_probs
    else:
        imp_df, val_col = get_model_importance(pipeline)
        contribs = imp_df[val_col].values

    df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Label": [clean_feature_label(f) for f in feature_names],
            "Contribution": contribs,
        }
    )
    df["AbsContribution"] = df["Contribution"].abs()
    df = df[df["AbsContribution"] > 1e-6].sort_values("AbsContribution", ascending=False)

    if df.empty:
        imp_df, val_col = get_model_importance(pipeline)
        imp_df = imp_df.rename(columns={val_col: "Contribution"})
        imp_df["Label"] = imp_df["Feature"].apply(clean_feature_label)
        imp_df["AbsContribution"] = imp_df["Contribution"].abs()
        df = imp_df

    top_df = df.head(top_n).copy().reset_index(drop=True)
    top_df["Direction"] = np.where(
        top_df["Contribution"] >= 0,
        "Increases Churn Risk",
        "Reduces Churn Risk",
    )
    return top_df[["Feature", "Label", "Contribution", "Direction"]]


def run_customer_prediction(
    model_name: str,
    input_dict: dict[str, Any],
    threshold_override: float | None = None,
) -> dict[str, Any]:
    """Run full prediction using saved pipeline + optimized threshold + explanation + retention."""
    cfg = load_model_config()
    resolved_name = cfg["best_model"] if model_name.startswith("Best Model") and cfg.get("best_model") else model_name

    pipeline = load_classifier(model_name)
    preprocessor = pipeline.named_steps.get("preprocessor") or load_preprocessor()
    threshold = float(threshold_override) if threshold_override is not None else get_model_threshold(resolved_name)

    result = predict_single(
        pipeline,
        resolved_name,
        input_dict,
        preprocessor,
        threshold=threshold,
    )
    factors_df = compute_contributing_factors(
        pipeline, resolved_name, input_dict, preprocessor, top_n=8
    )
    recommendations = get_recommendations(
        result["churn_score"], input_dict, resolved_name
    )
    return {
        "prediction": result,
        "factors": factors_df,
        "recommendations": recommendations,
    }
