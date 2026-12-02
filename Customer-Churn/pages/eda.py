"""
Page 4 – Exploratory Data Analysis
Interactive visualizations inside themed ChartCards across demographics, billing, MRR, and churn drivers.
"""

import os
import sys

import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from components import ChartCard, EmptyState, SectionHeader
from hooks import get_cached_dataset
from layouts import render_dashboard_layout
from services import get_customer_segmentation, get_mrr_by_contract
from src.data_loader import dataset_exists
from src.eda import (
    plot_churn_by_contract,
    plot_churn_by_gender,
    plot_churn_by_internet,
    plot_churn_by_payment,
    plot_churn_by_tenure_bins,
    plot_churn_distribution,
    plot_contract_distribution,
    plot_correlation_heatmap,
    plot_gender_distribution,
    plot_monthly_charges,
    plot_partner_dependents,
    plot_payment_distribution,
    plot_senior_citizen,
    plot_tenure_distribution,
    plot_tenure_vs_monthly,
    plot_total_charges,
)
from styles.theme import get_tokens

theme = render_dashboard_layout(
    title="Exploratory Analysis",
    subtitle="Interactive visualizations of customer demographics, subscriptions, MRR, and churn drivers.",
    breadcrumb="Analytics",
)
t = get_tokens(theme)

if not dataset_exists():
    EmptyState(
        title="No Dataset Loaded",
        description="Upload the dataset first in Dataset Explorer to explore visual analytics.",
        icon="📈",
        action_label="Open Dataset Explorer",
        action_page="Dataset Explorer",
        key="eda_empty_ds",
    )
    st.stop()

try:
    df = get_cached_dataset()
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

tabs = st.tabs([
    "Demographics",
    "Subscription & MRR",
    "Billing & Tenure",
    "Churn Analysis",
    "Segmentation & Correlations",
])

with tabs[0]:
    SectionHeader("Customer Demographics")
    c1, c2 = st.columns(2)
    with c1:
        ChartCard(
            plot_gender_distribution(df),
            title="Gender Distribution",
            caption="Gender distribution across active and historical accounts.",
            theme=theme,
            height=340,
        )
    with c2:
        ChartCard(
            plot_senior_citizen(df),
            title="Senior Citizen Distribution",
            caption="Breakdown of senior vs. non-senior subscribers.",
            theme=theme,
            height=340,
        )

    ChartCard(
        plot_partner_dependents(df),
        title="Partner & Dependents Distribution",
        caption="Customers without household ties often show distinct retention behavior.",
        theme=theme,
        height=350,
    )

with tabs[1]:
    SectionHeader("Subscription & Monthly Recurring Revenue")
    c1, c2 = st.columns(2)
    with c1:
        ChartCard(
            plot_contract_distribution(df),
            title="Contract Type Distribution",
            caption="Month-to-month contracts carry the lowest switching friction.",
            theme=theme,
            height=360,
        )
    with c2:
        ChartCard(
            plot_payment_distribution(df),
            title="Payment Method Distribution",
            caption="Comparison of manual vs. automatic payment channels.",
            theme=theme,
            height=360,
        )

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
        ChartCard(
            fig_mrr,
            title="Monthly Recurring Revenue by Contract & Churn",
            caption="Total monthly revenue retained vs. lost per contract tier.",
            theme=theme,
            height=360,
        )

with tabs[2]:
    SectionHeader("Billing & Tenure Dynamics")
    ChartCard(
        plot_tenure_distribution(df),
        title="Customer Tenure Distribution",
        caption="Shorter-tenure subscribers typically exhibit higher churn frequency.",
        theme=theme,
        height=360,
    )

    c1, c2 = st.columns(2)
    with c1:
        ChartCard(
            plot_monthly_charges(df),
            title="Monthly Charges Distribution",
            caption="Higher monthly charges correlate with elevated churn sensitivity.",
            theme=theme,
            height=340,
        )
    with c2:
        ChartCard(
            plot_total_charges(df),
            title="Total Charges Distribution",
            caption="Cumulative spend reflects combined tenure and monthly tier.",
            theme=theme,
            height=340,
        )

    ChartCard(
        plot_tenure_vs_monthly(df),
        title="Tenure vs. Monthly Charges",
        caption="Scatter relationship segmented by churn outcome.",
        theme=theme,
        height=370,
    )

with tabs[3]:
    SectionHeader("Churn Drivers")
    c1, c2 = st.columns(2)
    with c1:
        ChartCard(
            plot_churn_distribution(df),
            title="Churn vs. Retained",
            caption="Overall class distribution in the loaded dataset.",
            theme=theme,
            height=340,
        )
    with c2:
        ChartCard(
            plot_churn_by_gender(df),
            title="Churn Rate by Gender",
            caption="Percentage churn rate across gender groups.",
            theme=theme,
            height=340,
        )

    c3, c4 = st.columns(2)
    with c3:
        ChartCard(
            plot_churn_by_contract(df),
            title="Churn by Contract Type",
            caption="Term contracts show materially stronger retention than month-to-month.",
            theme=theme,
            height=350,
        )
    with c4:
        ChartCard(
            plot_churn_by_internet(df),
            title="Churn by Internet Service",
            caption="Churn count across DSL, Fiber optic, and No internet tiers.",
            theme=theme,
            height=350,
        )

    c5, c6 = st.columns(2)
    with c5:
        ChartCard(
            plot_churn_by_payment(df),
            title="Churn by Payment Method",
            caption="Automatic payment methods often exhibit lower churn than manual checks.",
            theme=theme,
            height=380,
        )
    with c6:
        ChartCard(
            plot_churn_by_tenure_bins(df),
            title="Churn Rate by Tenure Group",
            caption="Churn rate across tenure cohorts from onboarding (0-12m) to 61+ months.",
            theme=theme,
            height=380,
        )

with tabs[4]:
    SectionHeader("Customer Segmentation & Feature Correlations")
    seg_df = get_customer_segmentation(df)
    if not seg_df.empty:
        fig_seg = px.bar(
            seg_df,
            x="Contract",
            y="ChurnRate",
            color="InternetService",
            barmode="group",
            color_discrete_sequence=[t["primary"], t["warning"], t["info"]],
            text_auto=".1f",
        )
        fig_seg.update_layout(yaxis_title="Churn Rate (%)")
        ChartCard(
            fig_seg,
            title="Customer Segmentation: Churn Rate by Contract & Internet Tier",
            caption="Identifies high-churn combinations across subscription contract and internet service.",
            theme=theme,
            height=360,
        )

    ChartCard(
        plot_correlation_heatmap(df),
        title="Numerical Feature Correlation Heatmap",
        caption="Correlation coefficients among numerical features and encoded Churn (association, not causation).",
        theme=theme,
        height=440,
    )
