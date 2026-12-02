"""
Model training for the Customer Churn Prediction project.

Three models are implemented:
  1. Linear Regression  (baseline regression approach)
  2. Decision Tree Classifier
  3. Random Forest Classifier

Each model is wrapped in a sklearn Pipeline together with the fitted
ColumnTransformer preprocessor.  All hyperparameter tuning is performed
on the training set only (using cross-validation) so the test set remains
completely unseen until final evaluation.
"""

import json
import logging
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    CV_FOLDS,
    DT_MODEL_PATH,
    DT_PARAM_GRID,
    LR_MODEL_PATH,
    METADATA_PATH,
    METRICS_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    RF_MODEL_PATH,
    RF_PARAM_GRID,
)
from src.preprocessing import fit_and_save_preprocessor, get_feature_names_out

logger = logging.getLogger(__name__)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _ensure_models_dir():
    os.makedirs(MODELS_DIR, exist_ok=True)


def _cv_strategy():
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


# ─── 1. Linear Regression ─────────────────────────────────────────────────────

def train_linear_regression(X_train, y_train, preprocessor):
    """
    Train a Linear Regression model as a regression baseline.

    The raw regression output is clipped to [0, 1] at prediction time.
    This model is **not** a probabilistic classifier; outputs should be
    interpreted as churn scores, not calibrated probabilities.

    Returns
    -------
    pipeline : sklearn.pipeline.Pipeline
    cv_scores : np.ndarray  (R² scores on training folds)
    coefficients : dict  {feature_name: coef}
    """
    logger.info("Training Linear Regression …")
    t0 = time.time()

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LinearRegression()),
        ]
    )

    # Cross-validation using R² (native metric for LR)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    # LR doesn't have predict_proba; use neg_mean_squared_error
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=cv, scoring="r2"
    )
    logger.info("LR CV R² scores: %s  Mean=%.4f", cv_scores, cv_scores.mean())

    pipeline.fit(X_train, y_train)

    # Extract feature coefficients
    fitted_preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = get_feature_names_out(fitted_preprocessor)
    coefs = pipeline.named_steps["classifier"].coef_
    coefficients = dict(zip(feature_names, coefs))

    elapsed = time.time() - t0
    logger.info("Linear Regression trained in %.1f s", elapsed)

    _ensure_models_dir()
    joblib.dump(pipeline, LR_MODEL_PATH)
    logger.info("Saved Linear Regression to %s", LR_MODEL_PATH)

    return pipeline, cv_scores, coefficients


# ─── 2. Decision Tree ─────────────────────────────────────────────────────────

def train_decision_tree(X_train, y_train, preprocessor, tune: bool = True):
    """
    Train a Decision Tree Classifier with optional GridSearchCV tuning.

    Returns
    -------
    pipeline : sklearn.pipeline.Pipeline (best estimator)
    cv_scores : np.ndarray  (F1 scores on training folds)
    best_params : dict
    """
    logger.info("Training Decision Tree …")
    t0 = time.time()

    base_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                DecisionTreeClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    if tune:
        cv = _cv_strategy()
        grid_search = GridSearchCV(
            base_pipeline,
            DT_PARAM_GRID,
            cv=cv,
            scoring="f1",
            n_jobs=-1,
            refit=True,
            verbose=0,
        )
        grid_search.fit(X_train, y_train)
        pipeline = grid_search.best_estimator_
        best_params = grid_search.best_params_
        logger.info("DT best params: %s", best_params)
    else:
        pipeline = base_pipeline
        pipeline.fit(X_train, y_train)
        best_params = {}

    # Cross-validate the final model
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=_cv_strategy(), scoring="f1"
    )
    logger.info("DT CV F1 scores: %s  Mean=%.4f", cv_scores, cv_scores.mean())

    elapsed = time.time() - t0
    logger.info("Decision Tree trained in %.1f s", elapsed)

    _ensure_models_dir()
    joblib.dump(pipeline, DT_MODEL_PATH)
    logger.info("Saved Decision Tree to %s", DT_MODEL_PATH)

    return pipeline, cv_scores, best_params


# ─── 3. Random Forest ─────────────────────────────────────────────────────────

def train_random_forest(X_train, y_train, preprocessor, tune: bool = True):
    """
    Train a Random Forest Classifier with optional GridSearchCV tuning.

    Returns
    -------
    pipeline : sklearn.pipeline.Pipeline (best estimator)
    cv_scores : np.ndarray  (F1 scores on training folds)
    best_params : dict
    """
    logger.info("Training Random Forest …")
    t0 = time.time()

    base_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    if tune:
        cv = _cv_strategy()
        grid_search = GridSearchCV(
            base_pipeline,
            RF_PARAM_GRID,
            cv=cv,
            scoring="f1",
            n_jobs=-1,
            refit=True,
            verbose=0,
        )
        grid_search.fit(X_train, y_train)
        pipeline = grid_search.best_estimator_
        best_params = grid_search.best_params_
        logger.info("RF best params: %s", best_params)
    else:
        pipeline = base_pipeline
        pipeline.fit(X_train, y_train)
        best_params = {}

    # Cross-validate the final model
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=_cv_strategy(), scoring="f1"
    )
    logger.info("RF CV F1 scores: %s  Mean=%.4f", cv_scores, cv_scores.mean())

    elapsed = time.time() - t0
    logger.info("Random Forest trained in %.1f s", elapsed)

    _ensure_models_dir()
    joblib.dump(pipeline, RF_MODEL_PATH)
    logger.info("Saved Random Forest to %s", RF_MODEL_PATH)

    return pipeline, cv_scores, best_params


# ─── Train all models ─────────────────────────────────────────────────────────

def train_all_models(X_train, y_train, tune: bool = True, progress_callback=None):
    """
    Train all three models and persist them.

    Parameters
    ----------
    X_train, y_train : training data
    tune : bool  whether to run GridSearchCV (slower but better)
    progress_callback : callable(step: str, pct: int)  optional UI hook

    Returns
    -------
    dict with keys: lr_pipeline, dt_pipeline, rf_pipeline,
                    lr_cv, dt_cv, rf_cv,
                    lr_coefs, dt_params, rf_params,
                    preprocessor, feature_names
    """
    def _prog(msg, pct):
        logger.info("[%d%%] %s", pct, msg)
        if progress_callback:
            progress_callback(msg, pct)

    _prog("Fitting preprocessing pipeline …", 5)
    preprocessor = fit_and_save_preprocessor(X_train)
    feature_names = get_feature_names_out(preprocessor)

    _prog("Training Linear Regression …", 20)
    lr_pipeline, lr_cv, lr_coefs = train_linear_regression(X_train, y_train, preprocessor)

    _prog("Training Decision Tree …", 45)
    dt_pipeline, dt_cv, dt_params = train_decision_tree(X_train, y_train, preprocessor, tune=tune)

    _prog("Training Random Forest …", 70)
    rf_pipeline, rf_cv, rf_params = train_random_forest(X_train, y_train, preprocessor, tune=tune)

    _prog("Saving metadata …", 90)
    metadata = {
        "feature_names": feature_names,
        "numerical_features": list(X_train.select_dtypes(include="number").columns),
        "tune": tune,
        "lr_cv_r2_mean": float(lr_cv.mean()),
        "dt_cv_f1_mean": float(dt_cv.mean()),
        "rf_cv_f1_mean": float(rf_cv.mean()),
        "dt_best_params": dt_params,
        "rf_best_params": rf_params,
    }
    _ensure_models_dir()
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    _prog("All models trained successfully.", 100)

    return {
        "lr_pipeline": lr_pipeline,
        "dt_pipeline": dt_pipeline,
        "rf_pipeline": rf_pipeline,
        "lr_cv": lr_cv,
        "dt_cv": dt_cv,
        "rf_cv": rf_cv,
        "lr_coefs": lr_coefs,
        "dt_params": dt_params,
        "rf_params": rf_params,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
    }


# ─── Load saved models ────────────────────────────────────────────────────────

def load_model(name: str):
    """
    Load a saved model pipeline.

    Parameters
    ----------
    name : 'Linear Regression' | 'Decision Tree' | 'Random Forest'
    """
    path_map = {
        "Linear Regression": LR_MODEL_PATH,
        "Decision Tree": DT_MODEL_PATH,
        "Random Forest": RF_MODEL_PATH,
    }
    path = path_map.get(name)
    if path is None:
        raise ValueError(f"Unknown model name: '{name}'. Choose from {list(path_map)}")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model '{name}' not found at '{path}'. "
            "Please train the models first."
        )
    return joblib.load(path)


def models_exist() -> bool:
    """Return True if all three model files are present."""
    return all(
        os.path.exists(p)
        for p in [LR_MODEL_PATH, DT_MODEL_PATH, RF_MODEL_PATH]
    )


def load_metadata() -> dict:
    """Return model metadata dict or empty dict if not found."""
    if not os.path.exists(METADATA_PATH):
        return {}
    with open(METADATA_PATH) as f:
        return json.load(f)
