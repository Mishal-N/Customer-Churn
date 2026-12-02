"""
Page 1 – Home Dashboard
Displays 6 native KPI metric cards (2 rows of 3), white chart containers, and model readiness.
"""

import os
import sys

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import COLORS, MODEL_COLORS, TARGET_COLUMN
from src.data_loader import dataset_exists, get_dataset_info, load_dataset
from src.database import get_all_predictions
from src.eda import plot_churn_by_contract, plot_tenure_distribution
from src.evaluate_models import load_metrics
from src.train_models import models_exist
from src.ui_helpers import (
    load_brand_css,
    render_html,
    render_page_header,
    render_section_header,
)

load_brand_css()
render_page_header(
    "Home Dashboard",
    "Executive overview of subscription retention, customer churn, and model readiness.",
)

# ── Load data ─────────────────────────────────────────────────────────────────
if not dataset_exists():
    st.warning(
        "Dataset not found. Please upload the IBM Telco Customer Churn CSV "
        "through the **Dataset Explorer** page."
    )
    st.stop()

try:
    df = load_dataset()
    st.session_state["df"] = df
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

info = get_dataset_info(df)
churn_counts = info.get("churn_counts", {"Yes": 0, "No": 0})
total = info["n_rows"]
churned = churn_counts.get("Yes", 0)
retained = churn_counts.get("No", 0)
churn_rate = info.get("churn_rate", 0.0)
avg_monthly = float(df["MonthlyCharges"].mean()) if "MonthlyCharges" in df.columns else 0.0
retention_rate = (retained / total * 100) if total else 0.0

try:
    hist_df = get_all_predictions(risk_filter="High Risk")
    high_risk_count = len(hist_df)
except Exception:
    high_risk_count = 0

# ── Six Native KPI Cards (3 per row on desktop) ───────────────────────────────
render_section_header(
    "Key Retention Metrics",
    "Live summary computed from the loaded customer dataset and prediction history.",
)

r1_c1, r1_c2, r1_c3 = st.columns(3)
r1_c1.metric("Total Customers", f"{total:,}", help="Total customer records in dataset")
r1_c2.metric("Active Customers", f"{retained:,}", delta=f"{retention_rate:.1f}% retained")
r1_c3.metric("Churned Customers", f"{churned:,}", help="Historical cancellations")

r2_c1, r2_c2, r2_c3 = st.columns(3)
r2_c1.metric("Churn Rate", f"{churn_rate:.1f}%", help="Overall dataset churn rate")
r2_c2.metric("Average Monthly Charges", f"${avg_monthly:,.2f}", help="Mean monthly billing per customer")
r2_c3.metric("High-Risk Customers", f"{high_risk_count:,}", help="High-risk predictions saved in history")

# ── Row 1: Churn Distribution & Monthly Charges ───────────────────────────────
render_section_header(
    "Subscription & Revenue Overview",
    "Key churn patterns observed across the loaded customer dataset.",
)

col_a, col_b = st.columns(2)

with col_a:
    with st.container(border=True):
        render_html(
            "<div class='chart-card-title'>Customer Churn Distribution</div>"
            "<div class='chart-card-sub'>Retained vs. churned customer share</div>"
        )
        fig_pie = go.Figure(
            go.Pie(
                labels=["Retained", "Churned"],
                values=[retained, churned],
                marker_colors=[MODEL_COLORS["Retained"], MODEL_COLORS["Churned"]],
                hole=0.52,
                textinfo="label+percent",
                textfont=dict(size=12, color=COLORS["primary_text"]),
            )
        )
        fig_pie.update_layout(
            height=330,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=COLORS["primary_text"], family="Inter, sans-serif"),
            margin=dict(l=16, r=16, t=16, b=28),
            legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

with col_b:
    with st.container(border=True):
        render_html(
            "<div class='chart-card-title'>Monthly Charges by Churn</div>"
            "<div class='chart-card-sub'>Distribution of monthly billing amounts</div>"
        )
        fig_box = go.Figure()
        for label, color in [("No", MODEL_COLORS["Retained"]), ("Yes", MODEL_COLORS["Churned"])]:
            subset = df[df[TARGET_COLUMN] == label]["MonthlyCharges"]
            fig_box.add_trace(
                go.Box(
                    y=subset,
                    name="Retained" if label == "No" else "Churned",
                    marker_color=color,
                    boxmean=True,
                )
            )
        fig_box.update_layout(
            height=330,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=COLORS["primary_text"], family="Inter, sans-serif"),
            margin=dict(l=28, r=16, t=16, b=28),
            yaxis=dict(title="Monthly Charges ($)", gridcolor=COLORS["borders"]),
            legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_box, use_container_width=True)

# ── Row 2: Churn by Contract Type & Tenure Distribution ───────────────────────
col_c, col_d = st.columns(2)

with col_c:
    with st.container(border=True):
        render_html(
            "<div class='chart-card-title'>Churn by Contract Type</div>"
            "<div class='chart-card-sub'>Comparison across month-to-month and term plans</div>"
        )
        fig_contract = plot_churn_by_contract(df)
        fig_contract.update_layout(title=None, height=330, margin=dict(l=28, r=16, t=28, b=28))
        st.plotly_chart(fig_contract, use_container_width=True)

with col_d:
    with st.container(border=True):
        render_html(
            "<div class='chart-card-title'>Customer Tenure Distribution</div>"
            "<div class='chart-card-sub'>Account tenure (months) segmented by churn status</div>"
        )
        fig_tenure = plot_tenure_distribution(df)
        fig_tenure.update_layout(title=None, height=330, margin=dict(l=28, r=16, t=28, b=28))
        st.plotly_chart(fig_tenure, use_container_width=True)

# ── Model Status ──────────────────────────────────────────────────────────────
render_section_header(
    "Model Readiness",
    "Current training status and test-set metrics for the three comparative models.",
)

metrics = load_metrics()
col_m1, col_m2, col_m3 = st.columns(3)
model_specs = [
    ("Linear Regression", "Regression Baseline", MODEL_COLORS["Linear Regression"]),
    ("Decision Tree", "Interpretable Classifier", MODEL_COLORS["Decision Tree"]),
    ("Random Forest", "Ensemble Classifier", MODEL_COLORS["Random Forest"]),
]

for col, (name, mtype, accent) in zip([col_m1, col_m2, col_m3], model_specs):
    trained = models_exist()
    metric_val = "Awaiting training"
    if metrics and name in metrics:
        metric_val = (
            f"F1: {metrics[name].get('f1', 0):.3f} · "
            f"ROC-AUC: {metrics[name].get('roc_auc', 0):.3f}"
        )
    status = "Trained & Ready" if trained else "Not Trained"
    with col:
        with st.container(border=True):
            render_html(
                f"<div style='border-top:3px solid {accent}; padding-top:8px;'>"
                f"<div style='display:flex; justify-content:space-between; align-items:center;'>"
                f"<span style='font-weight:700; color:{accent}; font-size:0.98rem;'>{name}</span>"
                f"<span class='status-pill' style='font-size:0.72rem; padding:3px 9px;'>{status}</span>"
                f"</div>"
                f"<div style='color:#795D5D; font-size:0.82rem; margin-top:4px;'>{mtype}</div>"
                f"<div style='color:#351417; font-size:0.88rem; margin-top:8px; font-weight:600;'>{metric_val}</div>"
                f"</div>"
            )

if not models_exist():
    st.info("Navigate to **Model Training** in the sidebar to train all three models.")
