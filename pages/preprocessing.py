"""
Page 3 – Data Preprocessing
Shows the full preprocessing pipeline and train-test split details.
"""

import os
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import COLORS, MODEL_COLORS
from src.data_loader import dataset_exists, load_dataset
from src.preprocessing import prepare_data
from src.ui_helpers import (
    load_brand_css,
    render_page_header,
    render_section_header,
    render_styled_table,
)

load_brand_css()
render_page_header(
    "Preprocessing",
    "Leakage-free data cleaning, imputation, encoding, scaling, and stratified 80:20 split.",
)

if not dataset_exists():
    st.warning("Please upload the dataset first on the **Dataset Explorer** page.")
    st.stop()

with st.spinner("Loading and preparing dataset …"):
    try:
        df = load_dataset()
        prep = prepare_data(df)
    except Exception as e:
        st.error(f"Preprocessing error: {e}")
        st.stop()

# ── Original & Split Summary ──────────────────────────────────────────────────
render_section_header("Dataset & Split Summary")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Original Rows", f"{len(df):,}")
c2.metric("Duplicates Removed", int(df.duplicated().sum()))
c3.metric("Training Samples (80%)", f"{prep['n_train']:,}")
c4.metric("Test Samples (20%)", f"{prep['n_test']:,}")

# ── Missing Value & Encoding Tables ───────────────────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    render_section_header("Missing Value Strategy")
    strategy_df = pd.DataFrame(
        [
            {"Feature Type": "Numerical", "Strategy": "Median Imputation", "Columns": "tenure, MonthlyCharges, TotalCharges"},
            {"Feature Type": "Categorical", "Strategy": "Most Frequent", "Columns": "All categorical features"},
            {"Feature Type": "Target", "Strategy": "Drop if null", "Columns": "Churn"},
        ]
    )
    render_styled_table(strategy_df)

with col_right:
    render_section_header("Encoding & Scaling")
    enc_df = pd.DataFrame(
        [
            {"Step": "OneHotEncoder", "Applied To": "Categorical features", "Details": "drop='first', handle_unknown='ignore'"},
            {"Step": "StandardScaler", "Applied To": "Numerical features", "Details": "Zero mean, unit variance"},
            {"Step": "Target Encoding", "Applied To": "Churn", "Details": "Yes = 1, No = 0"},
        ]
    )
    render_styled_table(enc_df)

st.markdown(
    """
    <div class='info-box'>
        <strong>Leakage Prevention:</strong> The <code>ColumnTransformer</code> pipeline is
        fitted exclusively on the 80% training split and then applied to the 20% unseen test split.
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Class distribution ────────────────────────────────────────────────────────
render_section_header("Stratified Class Distribution")

dist = prep["class_distribution"]
col_a, col_b = st.columns(2)

for col_w, split_name, split_data in [
    (col_a, "Training Set", dist["train"]),
    (col_b, "Test Set", dist["test"]),
]:
    total_split = split_data["Retained"] + split_data["Churned"]
    churn_rate_split = split_data["Churned"] / total_split * 100
    with col_w:
        with st.container(border=True):
            st.markdown(
                f"<div class='chart-card-title'>{split_name}</div>"
                f"<div class='chart-card-sub'>Churn rate: {churn_rate_split:.1f}%</div>",
                unsafe_allow_html=True,
            )
            fig = go.Figure(
                go.Pie(
                    labels=["Retained", "Churned"],
                    values=[split_data["Retained"], split_data["Churned"]],
                    marker_colors=[MODEL_COLORS["Retained"], MODEL_COLORS["Churned"]],
                    hole=0.5,
                )
            )
            fig.update_layout(
                height=260,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=COLORS["primary_text"], family="Inter, sans-serif"),
                margin=dict(l=10, r=10, t=12, b=12),
                legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig, use_container_width=True)

# ── Processed preview ─────────────────────────────────────────────────────────
render_section_header("Training Feature Preview (First 5 Rows)")
render_styled_table(prep["X_train"].head())
