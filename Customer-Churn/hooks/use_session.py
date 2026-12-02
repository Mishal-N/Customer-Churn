"""Session state hooks for theme, sidebar collapse, search, notifications, and cached data."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st

from config import METADATA_PATH, RAW_DATA_PATH
from src.data_loader import dataset_exists, load_dataset
from src.database import get_all_predictions, initialise_database
from src.evaluate_models import load_metrics
from src.train_models import load_metadata, models_exist


def init_app_state() -> None:
    """Initialise global ChurnLens session state defaults safely."""
    defaults: dict[str, Any] = {
        "theme_mode": "light",
        "sidebar_collapsed": False,
        "global_search_query": "",
        "toasts": [],
        "active_page_title": "Home Dashboard",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def get_theme() -> str:
    """Return active theme ('light' or 'dark')."""
    return st.session_state.get("theme_mode", "light")


def toggle_theme() -> str:
    """Flip theme between light and dark and return the new theme."""
    new_theme = "dark" if get_theme() == "light" else "light"
    st.session_state["theme_mode"] = new_theme
    return new_theme


def is_sidebar_collapsed() -> bool:
    """Return True if desktop sidebar is in collapsed icon-rail mode."""
    return bool(st.session_state.get("sidebar_collapsed", False))


def toggle_sidebar() -> bool:
    """Toggle sidebar collapsed state."""
    new_val = not is_sidebar_collapsed()
    st.session_state["sidebar_collapsed"] = new_val
    return new_val


def push_toast(message: str, icon: str = "✨") -> None:
    """Queue a toast notification to be rendered in the layout."""
    queue = st.session_state.setdefault("toasts", [])
    queue.append({"message": message, "icon": icon})


def consume_toasts() -> list[dict[str, str]]:
    """Return and clear pending toast notifications."""
    toasts = list(st.session_state.get("toasts", []))
    st.session_state["toasts"] = []
    return toasts


def get_cached_dataset(force_reload: bool = False) -> pd.DataFrame | None:
    """Load and cache dataset in session state if available on disk."""
    if not force_reload and isinstance(st.session_state.get("df"), pd.DataFrame):
        return st.session_state["df"]
    if not dataset_exists():
        return None
    df = load_dataset()
    st.session_state["df"] = df
    return df


def get_cached_metrics() -> dict:
    """Return saved model evaluation metrics."""
    return load_metrics()


def get_cached_metadata() -> dict:
    """Return saved training metadata."""
    return load_metadata()


def get_cached_predictions() -> pd.DataFrame:
    """Safely fetch prediction history from SQLite."""
    try:
        initialise_database()
        return get_all_predictions()
    except Exception:
        return pd.DataFrame()


def get_notifications() -> list[dict[str, str]]:
    """Build real system notifications from dataset, model, and prediction state."""
    notes: list[dict[str, str]] = []

    if dataset_exists():
        df = get_cached_dataset()
        n_rows = len(df) if df is not None else 0
        notes.append({
            "level": "success",
            "title": "Dataset Ready",
            "detail": f"{n_rows:,} customer records loaded from telco_churn.csv.",
        })
    else:
        notes.append({
            "level": "warning",
            "title": "Dataset Missing",
            "detail": "Upload a Telco CSV in Dataset Explorer to unlock analytics.",
        })

    if models_exist():
        meta = get_cached_metadata()
        best_rf = meta.get("rf_cv_f1_mean")
        detail = (
            f"All 3 models ready (Random Forest CV F1: {best_rf:.3f})."
            if isinstance(best_rf, (int, float))
            else "All 3 ML models are trained and ready for scoring."
        )
        notes.append({"level": "info", "title": "ML Suite Active", "detail": detail})
    else:
        notes.append({
            "level": "warning",
            "title": "Models Untrained",
            "detail": "Run training in Model Training before predicting churn.",
        })

    hist_df = get_cached_predictions()
    if not hist_df.empty:
        high_cnt = int((hist_df["risk_category"] == "High Risk").sum())
        if high_cnt > 0:
            notes.append({
                "level": "danger",
                "title": "High-Risk Customers Flagged",
                "detail": f"{high_cnt:,} prediction(s) require proactive retention outreach.",
            })

    if not os.path.exists(RAW_DATA_PATH) and not os.path.exists(METADATA_PATH):
        notes.append({
            "level": "info",
            "title": "Getting Started",
            "detail": "Follow the left workspace steps from Dataset Explorer to Churn Prediction.",
        })

    return notes
