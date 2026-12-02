"""
Page 4 – Exploratory Data Analysis
Interactive visualisations inside white chart cards with business interpretations.
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_loader import dataset_exists, load_dataset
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
from src.ui_helpers import load_brand_css, render_page_header, render_section_header

load_brand_css()
render_page_header(
    "Exploratory Analysis",
    "Interactive visualizations of demographics, subscriptions, billing, and churn drivers.",
)

if not dataset_exists():
    st.warning("Please upload the dataset first on the **Dataset Explorer** page.")
    st.stop()

with st.spinner("Loading dataset …"):
    try:
        df = load_dataset()
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        st.stop()

tabs = st.tabs([
    "Demographics",
    "Subscription",
    "Billing & Tenure",
    "Churn Analysis",
    "Correlations",
])

with tabs[0]:
    render_section_header("Customer Demographics")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.plotly_chart(plot_gender_distribution(df), use_container_width=True)
            st.caption("The dataset shows a balanced gender split between male and female customers.")
    with c2:
        with st.container(border=True):
            st.plotly_chart(plot_senior_citizen(df), use_container_width=True)
            st.caption("Senior citizens represent a smaller segment and may exhibit distinct churn rates.")

    with st.container(border=True):
        st.plotly_chart(plot_partner_dependents(df), use_container_width=True)
        st.caption("Customers without partners or dependents may exhibit higher churn due to fewer household ties.")

with tabs[1]:
    render_section_header("Subscription Information")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.plotly_chart(plot_contract_distribution(df), use_container_width=True)
            st.caption("Month-to-month contracts are the most common and carry the lowest switching cost.")
    with c2:
        with st.container(border=True):
            st.plotly_chart(plot_payment_distribution(df), use_container_width=True)
            st.caption("Electronic check is the most common payment method and often correlates with elevated churn.")

with tabs[2]:
    render_section_header("Billing & Tenure")
    with st.container(border=True):
        st.plotly_chart(plot_tenure_distribution(df), use_container_width=True)
        st.caption("New customers (low tenure) churn more frequently, whereas long-tenured customers are more loyal.")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.plotly_chart(plot_monthly_charges(df), use_container_width=True)
            st.caption("Higher monthly charges are associated with elevated churn risk.")
    with c2:
        with st.container(border=True):
            st.plotly_chart(plot_total_charges(df), use_container_width=True)
            st.caption("Lower total charges often correspond to short-tenured accounts.")

    with st.container(border=True):
        st.plotly_chart(plot_tenure_vs_monthly(df), use_container_width=True)
        st.caption("Relationship between tenure and monthly charges, coloured by churn status.")

with tabs[3]:
    render_section_header("Churn Analysis")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.plotly_chart(plot_churn_distribution(df), use_container_width=True)
            st.caption("Overall class distribution showing class imbalance between retained and churned customers.")
    with c2:
        with st.container(border=True):
            st.plotly_chart(plot_churn_by_gender(df), use_container_width=True)
            st.caption("Churn rate by gender across the loaded dataset.")

    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            st.plotly_chart(plot_churn_by_contract(df), use_container_width=True)
            st.caption("Month-to-month contracts show substantially higher churn than annual or two-year plans.")
    with c4:
        with st.container(border=True):
            st.plotly_chart(plot_churn_by_internet(df), use_container_width=True)
            st.caption("Fiber optic internet customers show higher churn counts, potentially driven by higher pricing.")

    c5, c6 = st.columns(2)
    with c5:
        with st.container(border=True):
            st.plotly_chart(plot_churn_by_payment(df), use_container_width=True)
            st.caption("Electronic check payers show higher churn counts compared to automatic payment methods.")
    with c6:
        with st.container(border=True):
            st.plotly_chart(plot_churn_by_tenure_bins(df), use_container_width=True)
            st.caption("Churn rate decreases steadily as customer tenure increases.")

with tabs[4]:
    render_section_header("Correlation Analysis")
    with st.container(border=True):
        st.plotly_chart(plot_correlation_heatmap(df), use_container_width=True)
        st.caption(
            "Correlation heatmap for numerical features including encoded Churn. "
            "Tenure correlates negatively with churn, while MonthlyCharges correlates positively. "
            "Correlation does not imply causation."
        )
