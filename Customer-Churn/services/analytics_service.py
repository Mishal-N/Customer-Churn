"""Analytics data aggregation service built on real dataset and SQLite records."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd

from config import METADATA_PATH, RAW_DATA_PATH, TARGET_COLUMN
from src.data_loader import get_dataset_info
from utilities.formatters import format_timestamp


def get_system_timestamps() -> dict[str, str]:
    """Return real file modification timestamps for dataset and trained models."""
    ds_ts = (
        format_timestamp(os.path.getmtime(RAW_DATA_PATH))
        if os.path.exists(RAW_DATA_PATH)
        else "Not uploaded"
    )
    model_ts = (
        format_timestamp(os.path.getmtime(METADATA_PATH))
        if os.path.exists(METADATA_PATH)
        else "Not trained"
    )
    return {"dataset_updated": ds_ts, "models_trained": model_ts}


def get_dashboard_summary(df: pd.DataFrame, hist_df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Compute real KPI summary metrics from the loaded dataset and prediction history."""
    info = get_dataset_info(df)
    churn_counts = info.get("churn_counts", {"Yes": 0, "No": 0})
    total = int(info["n_rows"])
    churned = int(churn_counts.get("Yes", 0))
    retained = int(churn_counts.get("No", 0))
    churn_rate = float(info.get("churn_rate", 0.0))
    retention_rate = (retained / total * 100.0) if total else 0.0

    monthly_col = df["MonthlyCharges"] if "MonthlyCharges" in df.columns else pd.Series(dtype=float)
    avg_monthly = float(monthly_col.mean()) if not monthly_col.empty else 0.0
    total_mrr = float(monthly_col.sum()) if not monthly_col.empty else 0.0
    at_risk_mrr = (
        float(df.loc[df[TARGET_COLUMN] == "Yes", "MonthlyCharges"].sum())
        if "MonthlyCharges" in df.columns and TARGET_COLUMN in df.columns
        else 0.0
    )
    retained_mrr = (
        float(df.loc[df[TARGET_COLUMN] == "No", "MonthlyCharges"].sum())
        if "MonthlyCharges" in df.columns and TARGET_COLUMN in df.columns
        else 0.0
    )

    avg_tenure = float(df["tenure"].mean()) if "tenure" in df.columns else 0.0

    high_risk_count = 0
    if hist_df is not None and not hist_df.empty and "risk_category" in hist_df.columns:
        high_risk_count = int((hist_df["risk_category"] == "High Risk").sum())

    return {
        "total_customers": total,
        "retained_customers": retained,
        "churned_customers": churned,
        "churn_rate": churn_rate,
        "retention_rate": retention_rate,
        "avg_monthly_charges": avg_monthly,
        "total_mrr": total_mrr,
        "at_risk_mrr": at_risk_mrr,
        "retained_mrr": retained_mrr,
        "avg_tenure": avg_tenure,
        "high_risk_predictions": high_risk_count,
    }


def get_mrr_by_contract(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Monthly Recurring Revenue segmented by Contract and Churn status."""
    if not {"Contract", "MonthlyCharges", TARGET_COLUMN}.issubset(df.columns):
        return pd.DataFrame()
    grouped = (
        df.groupby(["Contract", TARGET_COLUMN], as_index=False)
        .agg(
            MRR=("MonthlyCharges", "sum"),
            AvgCharge=("MonthlyCharges", "mean"),
            Customers=("MonthlyCharges", "count"),
        )
    )
    grouped["Status"] = grouped[TARGET_COLUMN].map({"No": "Retained", "Yes": "Churned"}).fillna(grouped[TARGET_COLUMN])
    return grouped


def get_customer_segmentation(df: pd.DataFrame) -> pd.DataFrame:
    """Compute customer segmentation matrix across Contract and InternetService."""
    if not {"Contract", "InternetService", "MonthlyCharges", TARGET_COLUMN}.issubset(df.columns):
        return pd.DataFrame()
    seg = (
        df.groupby(["Contract", "InternetService"], as_index=False)
        .agg(
            Customers=(TARGET_COLUMN, "count"),
            Churned=(TARGET_COLUMN, lambda s: int((s == "Yes").sum())),
            ChurnRate=(TARGET_COLUMN, lambda s: float((s == "Yes").mean() * 100)),
            MRR=("MonthlyCharges", "sum"),
        )
    )
    return seg


def search_workspace(
    query: str,
    nav_items: list[tuple[str, str, str]],
    df: pd.DataFrame | None = None,
    hist_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Search navigation pages, dataset customer IDs, and prediction history."""
    q = query.strip().lower()
    if not q:
        return {"pages": [], "history": pd.DataFrame(), "dataset": pd.DataFrame()}

    matched_pages = [
        (label, path, key)
        for label, path, key in nav_items
        if q in label.lower()
    ]

    matched_hist = pd.DataFrame()
    if hist_df is not None and not hist_df.empty:
        mask = (
            hist_df["customer_id"].astype(str).str.lower().str.contains(q, na=False)
            | hist_df["model_name"].astype(str).str.lower().str.contains(q, na=False)
            | hist_df["risk_category"].astype(str).str.lower().str.contains(q, na=False)
        )
        matched_hist = hist_df.loc[mask].head(5)

    matched_ds = pd.DataFrame()
    if df is not None and not df.empty and "customerID" in df.columns:
        mask = df["customerID"].astype(str).str.lower().str.contains(q, na=False)
        matched_ds = df.loc[mask, [c for c in ["customerID", "Contract", "tenure", "MonthlyCharges", "Churn"] if c in df.columns]].head(5)

    return {
        "pages": matched_pages,
        "history": matched_hist,
        "dataset": matched_ds,
    }
