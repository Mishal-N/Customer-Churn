"""
Page 9 – Retention Actions
Professional risk-category cards, portfolio breakdown, and targeted retention playbooks.
"""

import os
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import COLORS, MODEL_COLORS
from src.database import get_all_predictions
from src.ui_helpers import (
    load_brand_css,
    render_html,
    render_page_header,
    render_section_header,
    render_styled_table,
)

load_brand_css()
render_page_header(
    "Retention Actions",
    "Segment predicted customers by churn risk and review targeted retention playbooks.",
)

# ── Risk Playbook Cards (Always visible) ──────────────────────────────────────
render_section_header(
    "Retention Playbooks by Risk Tier",
    "Recommended interventions aligned to predicted customer churn risk.",
)

p1, p2, p3 = st.columns(3)

with p1:
    c_high = MODEL_COLORS["High Risk"]
    render_html(
        f"""
        <div class='churnlens-card' style='border-top: 4px solid {c_high} !important;'>
            <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;'>
                <strong style='color:{c_high}; font-size:1.05rem;'>High Risk</strong>
                <span class='risk-high'>Above 60%</span>
            </div>
            <ul style='padding-left:18px; margin:0; color:#351417; font-size:0.9rem; line-height:1.65;'>
                <li>Personalized retention offers</li>
                <li>Targeted billing discounts</li>
                <li>Long-term contract upgrade incentives</li>
                <li>Dedicated customer support follow-up</li>
            </ul>
        </div>
        """
    )

with p2:
    c_med = MODEL_COLORS["Medium Risk"]
    render_html(
        f"""
        <div class='churnlens-card' style='border-top: 4px solid {c_med} !important;'>
            <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;'>
                <strong style='color:{c_med}; font-size:1.05rem;'>Medium Risk</strong>
                <span class='risk-medium'>30% – 60%</span>
            </div>
            <ul style='padding-left:18px; margin:0; color:#351417; font-size:0.9rem; line-height:1.65;'>
                <li>Proactive engagement campaigns</li>
                <li>Service improvement & add-on offers</li>
                <li>Customer satisfaction pulse surveys</li>
                <li>Usage & value check-in emails</li>
            </ul>
        </div>
        """
    )

with p3:
    c_low = MODEL_COLORS["Low Risk"]
    render_html(
        f"""
        <div class='churnlens-card' style='border-top: 4px solid {c_low} !important;'>
            <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;'>
                <strong style='color:{c_low}; font-size:1.05rem;'>Low Risk</strong>
                <span class='risk-low'>Below 30%</span>
            </div>
            <ul style='padding-left:18px; margin:0; color:#351417; font-size:0.9rem; line-height:1.65;'>
                <li>Loyalty rewards & recognition</li>
                <li>Subscription upgrade opportunities</li>
                <li>Referral incentive programmes</li>
                <li>Quarterly value summaries</li>
            </ul>
        </div>
        """
    )

# ── Portfolio Breakdown from Prediction History ───────────────────────────────
try:
    hist_df = get_all_predictions()
except Exception as e:
    st.error(f"Could not load prediction history: {e}")
    hist_df = pd.DataFrame()

if hist_df.empty:
    st.info(
        "No predictions stored in history yet. "
        "Run customer predictions on the **Churn Prediction** page to populate this portfolio."
    )
else:
    high_risk = hist_df[hist_df["risk_category"] == "High Risk"]
    medium_risk = hist_df[hist_df["risk_category"] == "Medium Risk"]
    low_risk = hist_df[hist_df["risk_category"] == "Low Risk"]

    render_section_header("Predicted Portfolio Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Predictions", len(hist_df))
    c2.metric("High Risk", len(high_risk))
    c3.metric("Medium Risk", len(medium_risk))
    c4.metric("Low Risk", len(low_risk))

    with st.container(border=True):
        st.markdown(
            "<div class='chart-card-title'>Risk Distribution Across Predictions</div>",
            unsafe_allow_html=True,
        )
        risk_counts = hist_df["risk_category"].value_counts().reset_index()
        risk_counts.columns = ["Risk Category", "Count"]
        color_map = {
            "High Risk": MODEL_COLORS["High Risk"],
            "Medium Risk": MODEL_COLORS["Medium Risk"],
            "Low Risk": MODEL_COLORS["Low Risk"],
        }
        fig = px.bar(
            risk_counts,
            x="Risk Category",
            y="Count",
            color="Risk Category",
            color_discrete_map=color_map,
            text="Count",
        )
        fig.update_layout(
            height=300,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=COLORS["primary_text"], family="Inter, sans-serif"),
            showlegend=False,
            yaxis=dict(gridcolor=COLORS["borders"]),
            xaxis=dict(showgrid=False),
            margin=dict(l=24, r=16, t=16, b=24),
        )
        st.plotly_chart(fig, use_container_width=True)

    for tier_label, subset_df in [
        ("High-Risk Customers", high_risk),
        ("Medium-Risk Customers", medium_risk),
        ("Low-Risk Customers", low_risk),
    ]:
        render_section_header(tier_label)
        if not subset_df.empty:
            render_styled_table(
                subset_df[["customer_id", "model_name", "churn_score", "prediction_date"]].head(20)
            )
        else:
            st.caption(f"No records in {tier_label}.")

st.markdown(
    """
    <div class='info-box'>
        <strong>Disclaimer:</strong> Recommendations are generated by a rule-based engine
        conditioned on predicted risk levels and customer attributes. They do not guarantee
        customer retention.
    </div>
    """,
    unsafe_allow_html=True,
)
