"""
Model evaluation utilities.
Computes Accuracy, Precision, Recall, F1, ROC-AUC and stores results.
"""

import json
import logging
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    classification_report,
)

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import METRICS_PATH, MODELS_DIR

logger = logging.getLogger(__name__)

MODEL_NAMES = ["Linear Regression", "Decision Tree", "Random Forest"]


# ─── Score helpers ────────────────────────────────────────────────────────────

def _get_scores(pipeline, X_test, model_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_pred_binary, y_score_continuous) for the given pipeline."""
    if model_name == "Linear Regression":
        raw = pipeline.predict(X_test)
        y_score = np.clip(raw, 0, 1)
        y_pred = (y_score >= 0.5).astype(int)
    else:
        y_pred = pipeline.predict(X_test)
        y_score = pipeline.predict_proba(X_test)[:, 1]
    return y_pred, y_score


def evaluate_single_model(
    pipeline,
    X_test,
    y_test,
    model_name: str,
) -> dict:
    """
    Evaluate one model on the test set.

    Returns a dict with all metrics plus raw arrays for curves.
    """
    y_pred, y_score = _get_scores(pipeline, X_test, model_name)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    try:
        roc_auc = roc_auc_score(y_test, y_score)
    except Exception:
        roc_auc = float("nan")

    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_score)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_score)
    report = classification_report(y_test, y_pred, output_dict=True)

    return {
        "model_name": model_name,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "confusion_matrix": cm.tolist(),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "precision_curve": prec_curve.tolist(),
        "recall_curve": rec_curve.tolist(),
        "classification_report": report,
        "y_pred": y_pred.tolist(),
        "y_score": y_score.tolist(),
    }


def evaluate_all_models(
    pipelines: dict,
    X_test,
    y_test,
) -> dict:
    """
    Evaluate all three models.

    Parameters
    ----------
    pipelines : dict  {'Linear Regression': pipeline, ...}
    X_test, y_test : test data

    Returns
    -------
    dict mapping model_name -> metrics_dict
    """
    results = {}
    for name, pipeline in pipelines.items():
        logger.info("Evaluating %s …", name)
        results[name] = evaluate_single_model(pipeline, X_test, y_test, name)

    # Persist metrics (serialisable subset only)
    _save_metrics(results)
    return results


def _save_metrics(results: dict):
    """Save a JSON-serialisable subset of evaluation metrics."""
    serialisable = {}
    for name, r in results.items():
        serialisable[name] = {
            k: v
            for k, v in r.items()
            if k not in ("fpr", "tpr", "precision_curve", "recall_curve",
                         "y_pred", "y_score", "confusion_matrix")
        }
        serialisable[name]["confusion_matrix"] = r["confusion_matrix"]
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(serialisable, f, indent=2)
    logger.info("Metrics saved to %s", METRICS_PATH)


def load_metrics() -> dict:
    """Load previously saved evaluation metrics."""
    if not os.path.exists(METRICS_PATH):
        return {}
    with open(METRICS_PATH) as f:
        return json.load(f)


def build_comparison_table(results: dict) -> pd.DataFrame:
    """Return a DataFrame suitable for display in the UI."""
    rows = []
    for name in MODEL_NAMES:
        if name not in results:
            continue
        r = results[name]
        rows.append(
            {
                "Model": name,
                "Accuracy": f"{r['accuracy']:.4f}",
                "Precision": f"{r['precision']:.4f}",
                "Recall": f"{r['recall']:.4f}",
                "F1-Score": f"{r['f1']:.4f}",
                "ROC-AUC": f"{r['roc_auc']:.4f}",
            }
        )
    return pd.DataFrame(rows)


def best_model(results: dict, metric: str = "f1") -> str:
    """Return the name of the model with the highest value for *metric*."""
    return max(
        (n for n in results if n in MODEL_NAMES),
        key=lambda n: results[n].get(metric, 0),
    )
