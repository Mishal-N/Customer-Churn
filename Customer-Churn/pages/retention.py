"""
Page 9 – Retention Actions
Risk-tier playbooks, portfolio breakdown, and prioritized customer action lists.
"""

import os
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from components import (
    ChartCard,
    DataTable,
    EmptyState,
    GlassCard,
    SectionHeader,
    StatCard,
    StatusBadge,
    render_html,
)
from hooks import get_cached_predictions
from layouts import render_dashboard_layout
from styles.theme import get_tokens
from utilities import format_number

theme = render_dashboard_layout(
    title="Retention Actions",
    subtitle="Segment predicted customers by churn risk and review targeted retention playbooks.",
    breadcrumb="Retention",
)
t = get_tokens(theme)

SectionHeader(
    "Retention Playbooks by Risk Tier",
    "Recommended interventions aligned to predicted customer churn risk.",
)

p1, p2, p3 = st.columns(3)

with p1:
    with GlassCard(accent_color=t["danger"]):
        render_html(
            f"""
            <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;'>
                <strong style='color:{t["danger"]}; font-size:1.05rem;'>High Risk</strong>
                {StatusBadge("Above 60%", "danger", dot=False)}
            </div>
            <ul style='padding-left:18px; margin:0; color:var(--cl-text-primary); font-size:0.89rem; line-height:1.7;'>
                <li>Personalized retention offers & fee waivers</li>
                <li>Targeted billing discounts</li>
                <li>Long-term contract upgrade incentives</li>
                <li>Dedicated customer success follow-up</li>
            </ul>
            """
        )

with p2:
    with GlassCard(accent_color=t["warning"]):
        render_html(
            f"""
            <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;'>
                <strong style='color:{t["warning"]}; font-size:1.05rem;'>Medium Risk</strong>
                {StatusBadge("30% – 60%", "warning", dot=False)}
            </div>
            <ul style='padding-left:18px; margin:0; color:var(--cl-text-primary); font-size:0.89rem; line-height:1.7;'>
                <li>Proactive engagement campaigns</li>
                <li>Service improvement & add-on bundles</li>
                <li>Customer satisfaction pulse surveys</li>
                <li>Usage & value check-in emails</li>
            </ul>
            """
        )

with p3:
    with GlassCard(accent_color=t["success"]):
        render_html(
            f"""
            <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;'>
                <strong style='color:{t["success"]}; font-size:1.05rem;'>Low Risk</strong>
                {StatusBadge("Below 30%", "success", dot=False)}
            </div>
            <ul style='padding-left:18px; margin:0; color:var(--cl-text-primary); font-size:0.89rem; line-height:1.7;'>
                <li>Loyalty rewards & recognition</li>
                <li>Subscription upgrade opportunities</li>
                <li>Referral incentive programmes</li>
                <li>Quarterly value summaries</li>
            </ul>
            """
        )

hist_df = get_cached_predictions()

if hist_df.empty:
    EmptyState(
        title="No Predicted Portfolio Yet",
        description="Run individual customer predictions on the Churn Prediction page to populate risk segments.",
        icon="🛡️",
        action_label="Score a Customer",
        action_page="Churn Prediction",
        key="ret_empty_cta",
    )
else:
    high_risk = hist_df[hist_df["risk_category"] == "High Risk"]
    medium_risk = hist_df[hist_df["risk_category"] == "Medium Risk"]
    low_risk = hist_df[hist_df["risk_category"] == "Low Risk"]

    SectionHeader("Predicted Portfolio Summary")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        StatCard("Total Scored", format_number(len(hist_df)), icon="📋", accent_color=t["primary"])
    with c2:
        StatCard("High Risk", format_number(len(high_risk)), icon="🚨", accent_color=t["danger"])
    with c3:
        StatCard("Medium Risk", format_number(len(medium_risk)), icon="⚠️", accent_color=t["warning"])
    with c4:
        StatCard("Low Risk", format_number(len(low_risk)), icon="✅", accent_color=t["success"])

    risk_counts = hist_df["risk_category"].value_counts().reset_index()
    risk_counts.columns = ["Risk Category", "Count"]
    color_map = {
        "High Risk": t["danger"],
        "Medium Risk": t["warning"],
        "Low Risk": t["success"],
    }
    fig = px.bar(
        risk_counts,
        x="Risk Category",
        y="Count",
        color="Risk Category",
        color_discrete_map=color_map,
        text="Count",
    )
    fig.update_layout(showlegend=False, margin=dict(l=24, r=16, t=12, b=24))
    ChartCard(fig, "Risk Distribution Across Scored Predictions", theme=theme, height=300)

    for tier_label, subset_df in [
        ("High-Risk Customers", high_risk),
        ("Medium-Risk Customers", medium_risk),
        ("Low-Risk Customers", low_risk),
    ]:
        SectionHeader(tier_label)
        if not subset_df.empty:
            DataTable(subset_df[["customer_id", "model_name", "churn_score", "prediction_date"]].head(20))
        else:
            st.caption(f"No records currently in {tier_label}.")

render_html(
    """
    <div class='info-box'>
        <strong>Disclaimer:</strong> Recommendations are generated by a rule-based engine
        conditioned on predicted risk levels and customer attributes. They do not guarantee
        customer retention.
    </div>
    """
)
