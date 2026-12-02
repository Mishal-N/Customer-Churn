"""
Page 3 – Data Preprocessing
Leakage-free cleaning, imputation, encoding, scaling, outlier detection,
before-and-after statistics, and stratified 80:20 split inspection.
"""

import os
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from components import ChartCard, DataTable, EmptyState, MetricCard, SectionHeader, render_html
from config import NUMERICAL_FEATURES
from hooks import get_cached_dataset
from layouts import render_dashboard_layout
from src.data_loader import dataset_exists
from src.preprocessing import get_feature_names_out, prepare_data
from styles.theme import get_tokens
from utilities import format_number

theme = render_dashboard_layout(
    title="Preprocessing",
    subtitle="Leakage-free data cleaning, imputation, encoding, scaling, outlier inspection & 80:20 split.",
    breadcrumb="Pipeline",
)
t = get_tokens(theme)

if not dataset_exists():
    EmptyState(
        title="No Dataset Loaded",
        description="Upload the dataset first in Dataset Explorer to inspect preprocessing splits.",
        icon="⚙️",
        action_label="Open Dataset Explorer",
        action_page="Dataset Explorer",
        key="prep_empty_ds",
    )
    st.stop()

with st.spinner("Preparing stratified preprocessing splits…"):
    try:
        df = get_cached_dataset()
        prep = prepare_data(df)
        pre_fitted = prep["preprocessor"].fit(prep["X_train"])
        transformed_cols = get_feature_names_out(pre_fitted)
    except Exception as e:
        st.error(f"Preprocessing error: {e}")
        st.stop()

SectionHeader("Dataset & Split Summary")
c1, c2, c3, c4 = st.columns(4)
with c1:
    MetricCard("Original Rows", format_number(len(df)), icon="📦", accent_color=t["primary"], delay_ms=0)
with c2:
    MetricCard("Duplicates Removed", str(int(df.duplicated().sum())), icon="🧹", accent_color=t["info"], delay_ms=60)
with c3:
    MetricCard("Training Set (80%)", format_number(prep["n_train"]), icon="🎯", accent_color=t["success"], delay_ms=120)
with c4:
    MetricCard("Unseen Test Set (20%)", format_number(prep["n_test"]), icon="🧪", accent_color=t["warning"], delay_ms=180)

# ── Before vs After Preprocessing Summary ─────────────────────────────────────
SectionHeader(
    "Before vs. After Preprocessing Summary",
    "Verification of schema transformation, missing-value elimination, and dimensionality.",
)
before_missing = int(df.isnull().sum().sum())
X_train_scaled = pre_fitted.transform(prep["X_train"])
after_missing = int(pd.DataFrame(X_train_scaled).isnull().sum().sum())

comparison_df = pd.DataFrame(
    [
        {"Attribute": "Sample Count", "Before Preprocessing": f"{len(df):,} total rows", "After Split & Transform": f"{prep['n_train']:,} train / {prep['n_test']:,} test"},
        {"Attribute": "Feature Columns", "Before Preprocessing": f"{len(df.columns)} raw (incl. customerID, Churn)", "After Split & Transform": f"{len(transformed_cols)} encoded & scaled features"},
        {"Attribute": "Missing Values", "Before Preprocessing": str(before_missing), "After Split & Transform": f"{after_missing} (training median/mode imputed)"},
        {"Attribute": "Numerical Scaling", "Before Preprocessing": "Raw units (months, $)", "After Split & Transform": "StandardScaler (mean ≈ 0, std ≈ 1 on train)"},
    ]
)
DataTable(comparison_df)

# ── IQR Outlier Detection ─────────────────────────────────────────────────────
SectionHeader(
    "Outlier Detection (IQR Method)",
    "Identifies extreme numerical observations using the 1.5 × IQR rule on the raw dataset.",
)
outlier_rows = []
for col in NUMERICAL_FEATURES:
    if col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < low) | (s > high)).sum())
        outlier_rows.append(
            {
                "Feature": col,
                "Q1": round(q1, 2),
                "Median": round(float(s.median()), 2),
                "Q3": round(q3, 2),
                "IQR Bounds": f"[{max(0.0, low):.1f}, {high:.1f}]",
                "Outliers": n_out,
                "Outlier %": f"{(n_out / len(s) * 100) if len(s) else 0:.2f}%",
            }
        )
DataTable(pd.DataFrame(outlier_rows))

col_left, col_right = st.columns(2)
with col_left:
    SectionHeader("Missing Value Strategy")
    strategy_df = pd.DataFrame(
        [
            {"Feature Type": "Numerical", "Strategy": "Median Imputation", "Columns": "tenure, MonthlyCharges, TotalCharges"},
            {"Feature Type": "Categorical", "Strategy": "Most Frequent", "Columns": "All categorical features"},
            {"Feature Type": "Target", "Strategy": "Drop if null", "Columns": "Churn"},
        ]
    )
    DataTable(strategy_df)

with col_right:
    SectionHeader("Encoding & Scaling")
    enc_df = pd.DataFrame(
        [
            {"Step": "OneHotEncoder", "Applied To": "Categorical features", "Details": "drop='first', handle_unknown='ignore'"},
            {"Step": "StandardScaler", "Applied To": "Numerical features", "Details": "Zero mean, unit variance"},
            {"Step": "Target Encoding", "Applied To": "Churn", "Details": "Yes = 1, No = 0"},
        ]
    )
    DataTable(enc_df)

render_html(
    """
    <div class='info-box'>
        <strong>Leakage Prevention:</strong> The <code>ColumnTransformer</code> pipeline is
        fitted exclusively on the 80% training split inside each CV fold and then applied to unseen validation/test data.
    </div>
    """
)

SectionHeader("Stratified Class Distribution")
dist = prep["class_distribution"]
col_a, col_b = st.columns(2)

for col_w, split_name, split_data in [
    (col_a, "Training Set (80%)", dist["train"]),
    (col_b, "Held-Out Test Set (20%)", dist["test"]),
]:
    total_split = split_data["Retained"] + split_data["Churned"]
    churn_rate_split = (split_data["Churned"] / total_split * 100) if total_split else 0.0
    fig = go.Figure(
        go.Pie(
            labels=["Retained", "Churned"],
            values=[split_data["Retained"], split_data["Churned"]],
            marker_colors=[t["chart_retained"], t["chart_churned"]],
            hole=0.55,
            textinfo="label+percent",
        )
    )
    fig.update_layout(
        margin=dict(l=12, r=12, t=12, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
    )
    with col_w:
        ChartCard(
            fig,
            title=split_name,
            subtitle=f"Stratified churn rate: {churn_rate_split:.1f}%",
            theme=theme,
            height=270,
        )

SectionHeader("Training Feature Preview (First 5 Rows)")
DataTable(prep["X_train"].head())
