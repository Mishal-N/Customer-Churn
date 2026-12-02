"""
Data loading utilities for the Customer Churn Prediction project.
Supports loading the IBM Telco dataset or any user-uploaded CSV.
"""

import io
import os
import logging

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    RAW_DATA_PATH,
    TARGET_COLUMN,
    CUSTOMER_ID_COLUMN,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    MAX_UPLOAD_SIZE_MB,
)

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = (
    NUMERICAL_FEATURES
    + CATEGORICAL_FEATURES
    + [TARGET_COLUMN]
)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Cast columns to expected dtypes and clean obvious issues."""
    df = df.copy()

    # TotalCharges is often imported as object because it may contain spaces
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # SeniorCitizen should be int/bool; sometimes comes as 'Yes'/'No'
    if "SeniorCitizen" in df.columns:
        if df["SeniorCitizen"].dtype == object:
            df["SeniorCitizen"] = df["SeniorCitizen"].map(
                {"Yes": 1, "No": 0, "1": 1, "0": 0}
            ).fillna(df["SeniorCitizen"])
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)

    # Target column – normalise to 'Yes'/'No' or 1/0
    if TARGET_COLUMN in df.columns:
        churn = df[TARGET_COLUMN].astype(str).str.strip()
        churn = churn.replace({"1": "Yes", "0": "No", "1.0": "Yes", "0.0": "No"})
        df[TARGET_COLUMN] = churn

    return df


def _validate_columns(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Return (valid, missing_columns)."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    return (len(missing) == 0, missing)


# ─── Public API ───────────────────────────────────────────────────────────────

def load_dataset(filepath: str | None = None) -> pd.DataFrame:
    """
    Load the customer churn dataset from *filepath* or the default path.

    Parameters
    ----------
    filepath : str, optional
        Path to a CSV file. Defaults to config.RAW_DATA_PATH.

    Returns
    -------
    pd.DataFrame
        Raw dataset with coerced column types.

    Raises
    ------
    FileNotFoundError
        When the file does not exist.
    ValueError
        When required columns are missing.
    """
    path = filepath or RAW_DATA_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Please upload a CSV file through the Dataset Explorer page."
        )

    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path)
    df = _coerce_types(df)

    valid, missing = _validate_columns(df)
    if not valid:
        raise ValueError(
            f"Dataset is missing required columns: {missing}. "
            "Please upload a valid IBM Telco Customer Churn dataset."
        )

    # Drop customerID from predictive features (keep for display)
    logger.info("Dataset loaded. Shape: %s", df.shape)
    return df


def load_from_upload(uploaded_file) -> pd.DataFrame:
    """
    Load a dataset from a Streamlit UploadedFile object.

    Parameters
    ----------
    uploaded_file : streamlit.runtime.uploaded_file_manager.UploadedFile

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    ValueError
        On validation failures.
    """
    # Size check
    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > MAX_UPLOAD_SIZE_MB:
        raise ValueError(
            f"File size {size_mb:.1f} MB exceeds the {MAX_UPLOAD_SIZE_MB} MB limit."
        )

    # Extension check
    name = uploaded_file.name.lower()
    if not name.endswith(".csv"):
        raise ValueError("Only CSV files are supported. Please upload a .csv file.")

    content = uploaded_file.read()
    df = pd.read_csv(io.BytesIO(content))

    if df.empty:
        raise ValueError("The uploaded file is empty.")

    df = _coerce_types(df)

    valid, missing = _validate_columns(df)
    if not valid:
        raise ValueError(
            f"Dataset is missing required columns: {missing}. "
            "Please upload a valid IBM Telco Customer Churn dataset."
        )

    # Persist to raw data directory for the session
    os.makedirs(os.path.dirname(RAW_DATA_PATH), exist_ok=True)
    df.to_csv(RAW_DATA_PATH, index=False)
    logger.info("Uploaded dataset saved to %s. Shape: %s", RAW_DATA_PATH, df.shape)
    return df


def get_dataset_info(df: pd.DataFrame) -> dict:
    """Return a dictionary of descriptive dataset statistics."""
    churn_col = df[TARGET_COLUMN] if TARGET_COLUMN in df.columns else None

    info = {
        "shape": df.shape,
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_stats": df.select_dtypes(include=[np.number]).describe().to_dict(),
    }

    if churn_col is not None:
        counts = churn_col.value_counts()
        info["churn_counts"] = counts.to_dict()
        info["churn_rate"] = float(
            (counts.get("Yes", 0) / len(df) * 100)
        )

    return info


def dataset_exists() -> bool:
    """Return True if the default raw dataset file is present."""
    return os.path.exists(RAW_DATA_PATH)
