"""
Page 2 – Dataset Explorer
Upload, preview, search, filter, and inspect the dataset.
"""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_loader import (
    dataset_exists,
    get_dataset_info,
    load_dataset,
    load_from_upload,
)
from src.ui_helpers import (
    load_brand_css,
    render_page_header,
    render_section_header,
    render_styled_table,
)

load_brand_css()
render_page_header(
    "Dataset Explorer",
    "Upload, validate, search, and inspect historical subscription customer records.",
)

# ── Upload section ────────────────────────────────────────────────────────────
render_section_header(
    "Upload Dataset",
    "Upload the IBM Telco Customer Churn CSV (available on Kaggle).",
)

with st.container(border=True):
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="dataset_upload")
    if uploaded:
        with st.spinner("Validating and saving dataset …"):
            try:
                df = load_from_upload(uploaded)
                st.success(f"Dataset uploaded successfully! Shape: {df.shape}")
                st.session_state["df"] = df
            except Exception as e:
                st.error(f"Upload failed: {e}")
                st.stop()

# ── Load from disk ────────────────────────────────────────────────────────────
if "df" not in st.session_state:
    if dataset_exists():
        try:
            st.session_state["df"] = load_dataset()
        except Exception as e:
            st.error(f"Error loading dataset: {e}")
            st.stop()
    else:
        st.info("No dataset found. Please upload the IBM Telco Customer Churn CSV above.")
        st.stop()

df: pd.DataFrame = st.session_state["df"]
info = get_dataset_info(df)

# ── Basic info ────────────────────────────────────────────────────────────────
render_section_header("Dataset Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{info['n_rows']:,}")
c2.metric("Columns", info["n_cols"])
c3.metric("Duplicate Rows", info["duplicate_rows"])
c4.metric("Churn Rate", f"{info.get('churn_rate', 0):.1f}%")

# ── Search & Filter Preview ───────────────────────────────────────────────────
render_section_header(
    "Data Preview & Filtering",
    "Filter records by churn status or contract type with horizontal scrolling.",
)

f1, f2, f3 = st.columns(3)
churn_filter = f1.selectbox("Churn Filter", ["All", "Yes", "No"])
contract_filter = f2.selectbox(
    "Contract Filter",
    ["All"] + sorted(df["Contract"].dropna().unique().tolist()) if "Contract" in df.columns else ["All"],
)
n_preview = f3.selectbox("Rows to Display", [5, 10, 25, 50], index=0)

filtered_df = df.copy()
if churn_filter != "All" and "Churn" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["Churn"] == churn_filter]
if contract_filter != "All" and "Contract" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["Contract"] == contract_filter]

render_styled_table(filtered_df.head(n_preview))

# ── Column info & Descriptive Statistics ──────────────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    render_section_header("Column Information")
    col_df = pd.DataFrame(
        {
            "Column": info["columns"],
            "Data Type": [info["dtypes"][c] for c in info["columns"]],
            "Missing": [info["missing_values"][c] for c in info["columns"]],
            "Missing %": [info["missing_pct"][c] for c in info["columns"]],
        }
    )
    render_styled_table(col_df)

with col_right:
    render_section_header("Descriptive Statistics")
    stats_df = df.describe().round(2).reset_index().rename(columns={"index": "Statistic"})
    render_styled_table(stats_df)

    missing_total = sum(info["missing_values"].values())
    if missing_total > 0:
        render_section_header("Columns with Missing Values")
        missing_df = pd.DataFrame(
            {
                "Column": list(info["missing_values"].keys()),
                "Missing Count": list(info["missing_values"].values()),
                "Missing %": list(info["missing_pct"].values()),
            }
        ).query("`Missing Count` > 0").reset_index(drop=True)
        render_styled_table(missing_df)
    else:
        st.success("No missing values found in the dataset.")

# ── Download ──────────────────────────────────────────────────────────────────
st.download_button(
    label="Download Dataset CSV",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="telco_churn.csv",
    mime="text/csv",
)
