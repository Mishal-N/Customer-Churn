"""
Page 11 – About Project
Architecture, methodology, dataset scope, and system documentation.
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from components import GlassCard, StatusBadge, render_html
from layouts import render_dashboard_layout
from styles.theme import get_tokens

theme = render_dashboard_layout(
    title="About Project",
    subtitle="Architecture, methodology, dataset scope, and limitations of ChurnLens.",
    breadcrumb="Documentation",
)
t = get_tokens(theme)

with GlassCard(accent_color=t["primary"]):
    render_html(
        f"""
        <div style='display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px;'>
            <div>
                <h3 style='margin:0; color:var(--cl-primary) !important;'>
                    Predicting Customer Churn for Subscription Retention
                </h3>
                <p style='color:var(--cl-text-secondary); margin:6px 0 0 0; font-size:0.91rem;'>
                    Comparative Machine Learning Classification using Linear Regression, Decision Tree, and Random Forest.
                </p>
            </div>
            {StatusBadge("ChurnLens Platform v2.0", "primary", dot=False)}
        </div>
        """
    )

tabs = st.tabs([
    "Overview",
    "Dataset",
    "Methodology",
    "Metrics",
    "Technology Stack",
    "Limitations",
    "Future Work",
])

with tabs[0]:
    with GlassCard():
        st.markdown(
            """
            ### Business Problem
            Subscription-based businesses lose recurring revenue when customers cancel their plans.
            Identifying customers likely to churn gives retention teams an opportunity to intervene proactively.

            ### Objectives
            1. Build an end-to-end binary churn prediction platform.
            2. Compare three machine learning approaches on an identical 80:20 stratified split.
            3. Surface interpretable feature importance and per-customer drivers.
            4. Generate actionable retention recommendations conditioned on risk level.
            """
        )

with tabs[1]:
    with GlassCard():
        st.markdown(
            """
            ### IBM Telco Customer Churn Dataset
            - **Features:** 20 input features across demographics, account tenure, services, and billing
            - **Target:** `Churn` (`Yes` = 1, `No` = 0)
            - **Limitation:** Contains historical churn labels rather than guaranteed next-month outcomes.
            """
        )

with tabs[2]:
    with GlassCard():
        st.markdown(
            """
            ### Preprocessing & Modelling Pipeline
            1. Remove `customerID` and duplicate rows.
            2. Coerce `TotalCharges` to numeric and impute missing values with training medians.
            3. Apply `StandardScaler` to numerical features and `OneHotEncoder(drop='first')` to categorical features.
            4. Fit preprocessing exclusively on the 80% training split to prevent data leakage.
            5. Train **Linear Regression** (regression baseline), **Decision Tree Classifier**, and **Random Forest Classifier**.
            """
        )

with tabs[3]:
    with GlassCard():
        st.markdown(
            """
            ### Evaluation Metrics
            - **Accuracy, Precision, Recall, F1-Score, ROC-AUC**
            - **Project Targets:** F1-Score > 0.75 and ROC-AUC > 0.82 (actual unseen test-set values are always reported without manipulation).
            """
        )

with tabs[4]:
    with GlassCard():
        st.markdown(
            """
            ### Technology Stack
            - **Language:** Python 3.12+
            - **Machine Learning:** Scikit-learn, Pandas, NumPy
            - **Frontend & Visualization:** Streamlit, Plotly, Modular Design System CSS (Light & Dark)
            - **Persistence & Reporting:** Joblib, SQLite, fpdf2
            """
        )

with tabs[5]:
    with GlassCard():
        st.markdown(
            """
            ### Known Limitations
            1. Linear Regression is a regression baseline, not a native classifier; its clipped score is not a calibrated probability.
            2. Historical dataset patterns may not generalize directly to all subscription industries.
            3. Class imbalance influences precision-recall trade-offs.
            4. Feature importance reflects association, not causal proof.
            """
        )

with tabs[6]:
    with GlassCard():
        st.markdown(
            """
            ### Future Enhancements
            - Probability calibration (Platt Scaling / Isotonic Regression)
            - REST API endpoint for real-time CRM scoring
            - Batch CSV prediction export
            - Docker containerisation for cloud deployment
            """
        )
