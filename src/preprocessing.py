"""
Data preprocessing pipeline for the Customer Churn Prediction project.

Design principles
-----------------
* All transformers are fitted exclusively on training data (no leakage).
* The fitted pipeline is saved to disk and reused at prediction time.
* customerID is never used as a predictive feature.
"""

import os
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    CATEGORICAL_FEATURES,
    CUSTOMER_ID_COLUMN,
    NUMERICAL_FEATURES,
    PIPELINE_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)

logger = logging.getLogger(__name__)


# ─── Build the preprocessor ───────────────────────────────────────────────────

def build_preprocessor() -> ColumnTransformer:
    """Return an *unfitted* ColumnTransformer for the standard feature set."""
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    drop="first",
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


# ─── Prepare the full dataset ─────────────────────────────────────────────────

def prepare_data(df: pd.DataFrame) -> dict:
    """
    Clean the raw dataframe and produce train / test splits.

    Returns a dictionary with keys:
        X_train, X_test, y_train, y_test,
        feature_names, class_distribution,
        n_train, n_test, preprocessor (unfitted)
    """
    df = df.copy()

    # ── 1. Drop customerID ────────────────────────────────────────────────────
    if CUSTOMER_ID_COLUMN in df.columns:
        df = df.drop(columns=[CUSTOMER_ID_COLUMN])

    # ── 2. Remove duplicate rows ──────────────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates()
    logger.info("Removed %d duplicate rows.", before - len(df))

    # ── 3. Fix TotalCharges (can be whitespace string in raw CSV) ─────────────
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # ── 4. Encode target ──────────────────────────────────────────────────────
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    churn_map = {"Yes": 1, "No": 0}
    df[TARGET_COLUMN] = (
        df[TARGET_COLUMN].astype(str).str.strip().map(churn_map)
    )
    if df[TARGET_COLUMN].isnull().any():
        raise ValueError(
            "Target column contains unexpected values after mapping. "
            "Expected 'Yes' / 'No' (or 1 / 0)."
        )

    # ── 5. Keep only the columns the pipeline uses ────────────────────────────
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")

    X = df[feature_cols]
    y = df[TARGET_COLUMN].astype(int)

    # ── 6. Stratified split ───────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    logger.info(
        "Train size: %d | Test size: %d | Churn rate train: %.2f%%",
        len(X_train),
        len(X_test),
        y_train.mean() * 100,
    )

    class_distribution = {
        "train": {"Retained": int((y_train == 0).sum()), "Churned": int((y_train == 1).sum())},
        "test": {"Retained": int((y_test == 0).sum()), "Churned": int((y_test == 1).sum())},
    }

    preprocessor = build_preprocessor()

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_cols,
        "class_distribution": class_distribution,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "preprocessor": preprocessor,
    }


# ─── Fit & save pipeline ──────────────────────────────────────────────────────

def fit_and_save_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Fit the preprocessor on training data and save it to disk."""
    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)
    os.makedirs(os.path.dirname(PIPELINE_PATH), exist_ok=True)
    joblib.dump(preprocessor, PIPELINE_PATH)
    logger.info("Preprocessor fitted and saved to %s", PIPELINE_PATH)
    return preprocessor


def load_preprocessor() -> ColumnTransformer:
    """Load a previously fitted preprocessor from disk."""
    if not os.path.exists(PIPELINE_PATH):
        raise FileNotFoundError(
            f"Preprocessing pipeline not found at '{PIPELINE_PATH}'. "
            "Please train the models first."
        )
    return joblib.load(PIPELINE_PATH)


# ─── Feature name extraction ──────────────────────────────────────────────────

def get_feature_names_out(preprocessor: ColumnTransformer) -> list[str]:
    """
    Return the feature names produced by the fitted ColumnTransformer.
    Compatible with sklearn >= 1.0.
    """
    try:
        return list(preprocessor.get_feature_names_out())
    except AttributeError:
        # Fallback for older sklearn versions
        names = list(NUMERICAL_FEATURES)
        cat_enc = preprocessor.named_transformers_["cat"]["encoder"]
        for i, cats in enumerate(cat_enc.categories_):
            col = CATEGORICAL_FEATURES[i]
            # drop='first' removes the first category
            for cat in cats[1:]:
                names.append(f"{col}_{cat}")
        return names


# ─── Single-row prediction preprocessing ─────────────────────────────────────

def preprocess_single_input(input_dict: dict, preprocessor: ColumnTransformer) -> np.ndarray:
    """
    Convert a user-supplied input dictionary to a model-ready array.

    Parameters
    ----------
    input_dict : dict
        Keys must match NUMERICAL_FEATURES + CATEGORICAL_FEATURES.
    preprocessor : fitted ColumnTransformer

    Returns
    -------
    np.ndarray of shape (1, n_features)
    """
    df = pd.DataFrame([input_dict])
    # Ensure numeric columns are float
    for col in NUMERICAL_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return preprocessor.transform(df)
