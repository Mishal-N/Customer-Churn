"""
Page 2 – Dataset Explorer
Upload, validate, search, filter, paginate, and export historical customer records.
"""

import math
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from components import (
    DataTable,
    EmptyState,
    FilterPanel,
    GlassCard,
    MetricCard,
    SectionHeader,
    ToastNotification,
)
from hooks import get_cached_dataset
from layouts import render_dashboard_layout
from src.data_loader import dataset_exists, get_dataset_info, load_from_upload
from styles.theme import get_tokens
from utilities import format_number, format_pct

theme = render_dashboard_layout(
    title="Dataset Explorer",
    subtitle="Upload, validate, search, filter, and paginate subscription customer records.",
    breadcrumb="Data",
)
t = get_tokens(theme)

SectionHeader(
    "Upload Dataset",
    "Upload the IBM Telco Customer Churn CSV to replace or initialize the active workspace dataset.",
)

with GlassCard(variant="frosted"):
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="dataset_upload")
    if uploaded:
        with st.spinner("Validating and saving dataset…"):
            try:
                df = load_from_upload(uploaded)
                st.session_state["df"] = df
                ToastNotification(f"Dataset uploaded ({len(df):,} rows)", icon="📂", immediate=True)
            except Exception as e:
                st.error(f"Upload failed: {e}")
                st.stop()

if not dataset_exists() and "df" not in st.session_state:
    EmptyState(
        title="No Dataset Found",
        description="Upload a valid IBM Telco Customer Churn CSV above to begin exploring records.",
        icon="📄",
    )
    st.stop()

try:
    df: pd.DataFrame = get_cached_dataset()
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

info = get_dataset_info(df)

SectionHeader("Dataset Overview")
c1, c2, c3, c4 = st.columns(4)
with c1:
    MetricCard("Total Rows", format_number(info["n_rows"]), icon="🗂️", accent_color=t["primary"], delay_ms=0)
with c2:
    MetricCard("Columns", str(info["n_cols"]), icon="🧱", accent_color=t["info"], delay_ms=60)
with c3:
    MetricCard(
        "Duplicate Rows",
        str(info["duplicate_rows"]),
        delta="Clean" if info["duplicate_rows"] == 0 else "Deduped on train",
        delta_variant="success" if info["duplicate_rows"] == 0 else "warning",
        icon="🔍",
        accent_color=t["warning"],
        delay_ms=120,
    )
with c4:
    MetricCard(
        "Churn Rate",
        format_pct(info.get("churn_rate", 0.0)),
        icon="📊",
        accent_color=t["danger"],
        delay_ms=180,
    )

SectionHeader(
    "Data Preview, Filtering & Pagination",
    "Search by customer ID, filter by churn/contract, and browse pages.",
)

contract_opts = (
    ["All"] + sorted(df["Contract"].dropna().unique().tolist())
    if "Contract" in df.columns
    else ["All"]
)
fvals = FilterPanel(
    [
        {"key": "ds_search", "label": "Search Customer ID", "type": "search", "placeholder": "e.g. CUST- or 7590"},
        {"key": "ds_churn", "label": "Churn Status", "type": "select", "options": ["All", "Yes", "No"]},
        {"key": "ds_contract", "label": "Contract Type", "type": "select", "options": contract_opts},
        {"key": "ds_page_size", "label": "Rows per Page", "type": "select", "options": [10, 25, 50, 100]},
    ]
)

filtered_df = df.copy()
if fvals["ds_search"] and "customerID" in filtered_df.columns:
    filtered_df = filtered_df[
        filtered_df["customerID"].astype(str).str.contains(fvals["ds_search"], case=False, na=False)
    ]
if fvals["ds_churn"] != "All" and "Churn" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["Churn"] == fvals["ds_churn"]]
if fvals["ds_contract"] != "All" and "Contract" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["Contract"] == fvals["ds_contract"]]

page_size = int(fvals["ds_page_size"])
total_rows = len(filtered_df)
total_pages = max(1, math.ceil(total_rows / page_size))

p_col1, p_col2 = st.columns([3, 1])
with p_col2:
    page_num = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1, key="ds_page_num")
start_idx = (int(page_num) - 1) * page_size
end_idx = min(start_idx + page_size, total_rows)
with p_col1:
    st.caption(f"Showing rows {start_idx + 1 if total_rows else 0}–{end_idx} of {total_rows:,} matching records (Page {int(page_num)}/{total_pages})")

DataTable(filtered_df.iloc[start_idx:end_idx])

col_left, col_right = st.columns(2)

with col_left:
    SectionHeader("Column Schema")
    col_df = pd.DataFrame(
        {
            "Column": info["columns"],
            "Data Type": [info["dtypes"][c] for c in info["columns"]],
            "Missing": [info["missing_values"][c] for c in info["columns"]],
            "Missing %": [info["missing_pct"][c] for c in info["columns"]],
        }
    )
    DataTable(col_df)

with col_right:
    SectionHeader("Descriptive Statistics")
    stats_df = df.describe().round(2).reset_index().rename(columns={"index": "Statistic"})
    DataTable(stats_df)

    missing_total = sum(info["missing_values"].values())
    if missing_total > 0:
        SectionHeader("Columns with Missing Values")
        missing_df = (
            pd.DataFrame(
                {
                    "Column": list(info["missing_values"].keys()),
                    "Missing Count": list(info["missing_values"].values()),
                    "Missing %": list(info["missing_pct"].values()),
                }
            )
            .query("`Missing Count` > 0")
            .reset_index(drop=True)
        )
        DataTable(missing_df)
    else:
        st.success("No missing values detected across any column.")

cleaned_df = df.drop_duplicates().copy()
if "TotalCharges" in cleaned_df.columns:
    cleaned_df["TotalCharges"] = pd.to_numeric(cleaned_df["TotalCharges"], errors="coerce")
    cleaned_df["TotalCharges"] = cleaned_df["TotalCharges"].fillna(cleaned_df["TotalCharges"].median())

d_col1, d_col2 = st.columns(2)
with d_col1:
    st.download_button(
        label="Download Raw Dataset CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="telco_churn.csv",
        mime="text/csv",
        width="stretch",
    )
with d_col2:
    st.download_button(
        label="Download Cleaned Dataset CSV",
        data=cleaned_df.to_csv(index=False).encode("utf-8"),
        file_name="telco_churn_cleaned.csv",
        mime="text/csv",
        width="stretch",
    )
