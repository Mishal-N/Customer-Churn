"""
Page 1 – Home Dashboard
Executive overview with KPI StatCards, interactive MRR/tenure/segmentation charts, and model readiness.
"""

import os
import sys

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from components import ChartCard, EmptyState, GlassCard, SectionHeader, StatCard, StatusBadge, render_html
from config import TARGET_COLUMN
from hooks import get_cached_dataset, get_cached_metrics, get_cached_predictions
from layouts import render_dashboard_layout
from services import get_customer_segmentation, get_dashboard_summary, get_mrr_by_contract
from src.data_loader import dataset_exists
from src.eda import (
    plot_churn_by_contract,
    plot_churn_by_payment,
    plot_monthly_charges,
    plot_tenure_distribution,
)
from src.train_models import models_exist
from styles.theme import get_tokens
from utilities import format_currency, format_number, format_pct

theme = render_dashboard_layout(
    title="Home Dashboard",
    subtitle="Executive overview of subscription retention, recurring revenue, and ML model readiness.",
    breadcrumb="Overview",
)
t = get_tokens(theme)

if not dataset_exists():
    EmptyState(
        title="No Dataset Loaded",
        description="Upload the IBM Telco Customer Churn CSV in Dataset Explorer to unlock live analytics.",
        icon="📂",
        action_label="Go to Dataset Explorer",
        action_page="Dataset Explorer",
        key="dash_empty_ds",
    )
    st.stop()

try:
    df = get_cached_dataset()
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

hist_df = get_cached_predictions()
summary = get_dashboard_summary(df, hist_df)

# ── KPI StatCards (2 rows of 3) ───────────────────────────────────────────────
SectionHeader(
    "Key Retention Metrics",
    "Live KPIs computed directly from the loaded subscription dataset and SQLite prediction history.",
)

r1_c1, r1_c2, r1_c3 = st.columns(3)
with r1_c1:
    StatCard(
        label="Total Customers",
        value=format_number(summary["total_customers"]),
        delta=f"Avg tenure {summary['avg_tenure']:.1f} mo",
        delta_variant="info",
        icon="👥",
        accent_color=t["primary"],
        helper="Active + churned accounts",
        delay_ms=0,
    )
with r1_c2:
    StatCard(
        label="Active Retained",
        value=format_number(summary["retained_customers"]),
        delta=format_pct(summary["retention_rate"]) + " retained",
        delta_variant="success",
        icon="🛡️",
        accent_color=t["success"],
        helper=f"MRR: {format_currency(summary['retained_mrr'])}",
        delay_ms=60,
    )
with r1_c3:
    StatCard(
        label="Churned Accounts",
        value=format_number(summary["churned_customers"]),
        delta=format_pct(summary["churn_rate"]) + " churn rate",
        delta_variant="danger",
        icon="📉",
        accent_color=t["danger"],
        helper=f"At-risk MRR: {format_currency(summary['at_risk_mrr'])}",
        delay_ms=120,
    )

r2_c1, r2_c2, r2_c3 = st.columns(3)
with r2_c1:
    StatCard(
        label="Monthly Recurring Revenue",
        value=format_currency(summary["total_mrr"]),
        delta=f"ARPU {format_currency(summary['avg_monthly_charges'])}",
        delta_variant="primary",
        icon="💳",
        accent_color=t["primary"],
        helper="Sum of MonthlyCharges",
        delay_ms=160,
    )
with r2_c2:
    StatCard(
        label="Avg Monthly Charges",
        value=format_currency(summary["avg_monthly_charges"]),
        delta="Per customer",
        delta_variant="neutral",
        icon="🧾",
        accent_color=t["warning"],
        helper="Mean billing rate",
        delay_ms=220,
    )
with r2_c3:
    StatCard(
        label="High-Risk Flagged",
        value=format_number(summary["high_risk_predictions"]),
        delta="Scored history",
        delta_variant="danger" if summary["high_risk_predictions"] > 0 else "neutral",
        icon="🚨",
        accent_color=t["danger"],
        helper="Predictions above 60% score",
        delay_ms=280,
    )

# ── Row 1: Churn Distribution & Monthly Recurring Revenue ─────────────────────
SectionHeader(
    "Retention & Revenue Breakdown",
    "Interactive distributions across churn status, contract MRR, tenure, and billing tiers.",
)

col_a, col_b = st.columns(2)

with col_a:
    fig_pie = go.Figure(
        go.Pie(
            labels=["Retained", "Churned"],
            values=[summary["retained_customers"], summary["churned_customers"]],
            marker_colors=[t["chart_retained"], t["chart_churned"]],
            hole=0.56,
            textinfo="label+percent",
            textfont=dict(size=12),
            hovertemplate="<b>%{label}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
        )
    )
    fig_pie.update_layout(
        margin=dict(l=16, r=16, t=12, b=28),
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
    )
    ChartCard(
        fig_pie,
        title="Customer Churn Distribution",
        subtitle="Retained vs. churned customer share",
        theme=theme,
        height=330,
    )

with col_b:
    mrr_df = get_mrr_by_contract(df)
    if not mrr_df.empty:
        fig_mrr = px.bar(
            mrr_df,
            x="Contract",
            y="MRR",
            color="Status",
            barmode="group",
            color_discrete_map={"Retained": t["chart_retained"], "Churned": t["chart_churned"]},
            text_auto="$.2s",
        )
        fig_mrr.update_layout(
            margin=dict(l=28, r=16, t=12, b=28),
            yaxis_title="Monthly Recurring Revenue ($)",
            legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        )
        ChartCard(
            fig_mrr,
            title="Monthly Recurring Revenue by Contract",
            subtitle="Retained vs. churned MRR across subscription terms",
            theme=theme,
            height=330,
        )

# ── Row 2: Tenure Analysis & Payment Method Analysis ──────────────────────────
col_c, col_d = st.columns(2)

with col_c:
    fig_tenure = plot_tenure_distribution(df)
    fig_tenure.update_layout(margin=dict(l=28, r=16, t=16, b=28))
    ChartCard(
        fig_tenure,
        title="Customer Tenure Analysis",
        subtitle="Account tenure (months) segmented by churn status",
        theme=theme,
        height=330,
    )

with col_d:
    fig_payment = plot_churn_by_payment(df)
    fig_payment.update_layout(margin=dict(l=28, r=16, t=16, b=40))
    ChartCard(
        fig_payment,
        title="Payment Method Analysis",
        subtitle="Churn vs. retention volume by billing channel",
        theme=theme,
        height=330,
    )

# ── Row 3: Contract Type, Monthly Charges & Customer Segmentation ─────────────
col_e, col_f = st.columns(2)

with col_e:
    fig_contract = plot_churn_by_contract(df)
    fig_contract.update_layout(margin=dict(l=28, r=16, t=16, b=28))
    ChartCard(
        fig_contract,
        title="Contract Type Analysis",
        subtitle="Month-to-month vs. annual and two-year retention",
        theme=theme,
        height=330,
    )

with col_f:
    fig_charges = plot_monthly_charges(df)
    fig_charges.update_layout(margin=dict(l=28, r=16, t=16, b=28))
    ChartCard(
        fig_charges,
        title="Monthly Charges Distribution",
        subtitle="Billing tier density across retained and churned cohorts",
        theme=theme,
        height=330,
    )

seg_df = get_customer_segmentation(df)
if not seg_df.empty:
    fig_seg = px.scatter(
        seg_df,
        x="Contract",
        y="InternetService",
        size="Customers",
        color="ChurnRate",
        color_continuous_scale=[t["chart_retained"], t["warning"], t["chart_churned"]],
        hover_data={"Customers": True, "Churned": True, "ChurnRate": ":.1f", "MRR": ":$,.0f"},
        size_max=48,
    )
    fig_seg.update_layout(
        margin=dict(l=28, r=20, t=16, b=28),
        yaxis_title="Internet Service Tier",
        coloraxis_colorbar_title="Churn %",
    )
    ChartCard(
        fig_seg,
        title="Customer Segmentation Matrix",
        subtitle="Bubble size = customer count · Color = actual segment churn rate (%)",
        theme=theme,
        height=340,
    )

# ── Model Readiness Suite ─────────────────────────────────────────────────────
SectionHeader(
    "AI Classification Suite Readiness",
    "Auto-selected best model and comparative performance across the ML engine.",
)

from src.ml_engine import load_advanced_metrics, load_model_config

adv = load_advanced_metrics()
cfg = load_model_config()
metrics = get_cached_metrics()

if adv and adv.get("models"):
    best_name = cfg.get("best_model", "")
    models_dict = adv["models"]
    top_names = list(models_dict.keys())[:3]
    if best_name and best_name not in top_names:
        top_names = [best_name] + top_names[:2]
    cols_m = st.columns(len(top_names))
    for col, name in zip(cols_m, top_names):
        entry = models_dict[name]
        is_best = name == best_name
        accent = t["primary"] if is_best else t["info"]
        badge = StatusBadge("★ Best Model", "primary") if is_best else StatusBadge("Trained", "success")
        metric_val = f"CV F1: {entry.get('cv_f1_mean', 0):.3f} · Test F1: {entry.get('f1', 0):.3f} · AUC: {entry.get('roc_auc', 0):.3f}"
        with col:
            render_html(
                f"""
                <div class='cl-stat-card' style='border-top: 3px solid {accent};'>
                    <div class='cl-stat-top'>
                        <span style='font-weight:700; color:{accent}; font-size:0.98rem;'>{name}</span>
                        {badge}
                    </div>
                    <div style='color:var(--cl-text-secondary); font-size:0.8rem; margin-top:6px;'>{entry.get('family', 'Classifier')} · Thresh {entry.get('optimized_threshold', 0.5):.2f}</div>
                    <div style='color:var(--cl-text-primary); font-size:0.9rem; font-weight:700; margin-top:10px;'>{metric_val}</div>
                </div>
                """
            )
else:
    trained = models_exist()
    model_specs = [
        ("Linear Regression", "Regression Baseline", t["info"]),
        ("Decision Tree", "Interpretable Classifier", t["warning"]),
        ("Random Forest", "Ensemble Classifier", t["primary"]),
    ]
    cols_m = st.columns(3)
    for col, (name, mtype, accent) in zip(cols_m, model_specs):
        metric_val = "Awaiting training"
        if metrics and name in metrics:
            metric_val = (
                f"F1: {metrics[name].get('f1', 0):.3f} · "
                f"ROC-AUC: {metrics[name].get('roc_auc', 0):.3f}"
            )
        badge = StatusBadge("Trained & Ready", "success") if trained else StatusBadge("Not Trained", "warning")
        with col:
            render_html(
                f"""
                <div class='cl-stat-card' style='border-top: 3px solid {accent};'>
                    <div class='cl-stat-top'>
                        <span style='font-weight:700; color:{accent}; font-size:0.98rem;'>{name}</span>
                        {badge}
                    </div>
                    <div style='color:var(--cl-text-secondary); font-size:0.8rem; margin-top:6px;'>{mtype}</div>
                    <div style='color:var(--cl-text-primary); font-size:0.95rem; font-weight:700; margin-top:10px;'>{metric_val}</div>
                </div>
                """
            )

    if not trained:
        EmptyState(
            title="Models Not Trained Yet",
            description="Train the ML classification suite to unlock live customer scoring.",
            icon="⚙️",
            action_label="Open Model Training",
            action_page="Model Training",
            key="dash_train_cta",
        )
