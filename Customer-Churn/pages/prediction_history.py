"""
Page 10 – Prediction History
Search, filter, sort, paginate, export, and safely manage stored predictions with confirmation modals.
"""

import math
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from components import (
    ConfirmationModal,
    DataTable,
    EmptyState,
    FilterPanel,
    GlassCard,
    MetricCard,
    SectionHeader,
    ToastNotification,
)
from layouts import render_dashboard_layout
from src.database import (
    delete_all_predictions,
    delete_prediction,
    get_all_predictions,
    get_prediction_count,
    initialise_database,
)
from styles.theme import get_tokens
from utilities import format_number

theme = render_dashboard_layout(
    title="Prediction History",
    subtitle="Search, filter, sort, paginate, and manage customer churn predictions stored in SQLite.",
    breadcrumb="Audit Log",
)
t = get_tokens(theme)

initialise_database()
total = get_prediction_count()

c1, c2, c3 = st.columns(3)
try:
    all_df = get_all_predictions()
except Exception as e:
    st.error(f"Database error: {e}")
    st.stop()

high_cnt = int((all_df["risk_category"] == "High Risk").sum()) if not all_df.empty else 0
churn_cnt = int((all_df["churn_status"] == "Churn").sum()) if not all_df.empty else 0

with c1:
    MetricCard("Stored Predictions", format_number(total), icon="🗃️", accent_color=t["primary"])
with c2:
    MetricCard("Predicted Churns", format_number(churn_cnt), icon="📉", accent_color=t["danger"])
with c3:
    MetricCard("High-Risk Flagged", format_number(high_cnt), icon="🚨", accent_color=t["warning"])

SectionHeader("Search, Filter & Sort")
fvals = FilterPanel(
    [
        {"key": "hist_cid", "label": "Search Customer ID", "type": "search", "placeholder": "e.g. CUST-1042"},
        {"key": "hist_model", "label": "Model", "type": "select", "options": ["All", "Logistic Regression", "Random Forest", "XGBoost", "Gradient Boosting", "Decision Tree", "Support Vector Machine", "Extra Trees", "LightGBM", "CatBoost", "Linear Regression"]},
        {"key": "hist_risk", "label": "Risk Tier", "type": "select", "options": ["All", "High Risk", "Medium Risk", "Low Risk"]},
        {"key": "hist_sort", "label": "Sort By", "type": "select", "options": ["Newest First", "Oldest First", "Highest Score", "Lowest Score"]},
        {"key": "hist_psize", "label": "Rows / Page", "type": "select", "options": [10, 25, 50]},
    ]
)

try:
    df = get_all_predictions(
        model_filter=fvals["hist_model"],
        risk_filter=fvals["hist_risk"],
        search_customer=fvals["hist_cid"],
    )
except Exception as e:
    st.error(f"Database error: {e}")
    st.stop()

if df.empty:
    EmptyState(
        title="No Prediction Records Found",
        description="Run a customer prediction or clear your active filters to inspect stored records.",
        icon="🕒",
        action_label="Score a Customer",
        action_page="Churn Prediction",
        key="hist_empty_cta",
    )
else:
    sort_choice = fvals["hist_sort"]
    if sort_choice == "Oldest First":
        df = df.sort_values("id", ascending=True)
    elif sort_choice == "Highest Score":
        df = df.sort_values("churn_score", ascending=False)
    elif sort_choice == "Lowest Score":
        df = df.sort_values("churn_score", ascending=True)
    else:
        df = df.sort_values("id", ascending=False)

    page_size = int(fvals["hist_psize"])
    total_rows = len(df)
    total_pages = max(1, math.ceil(total_rows / page_size))

    p1, p2 = st.columns([3, 1])
    with p2:
        page_num = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1, key="hist_page_num")
    start_idx = (int(page_num) - 1) * page_size
    end_idx = min(start_idx + page_size, total_rows)
    with p1:
        st.caption(f"Showing {start_idx + 1}–{end_idx} of {total_rows:,} record(s) (Page {int(page_num)}/{total_pages})")

    display_df = df.iloc[start_idx:end_idx].rename(
        columns={
            "id": "ID",
            "customer_id": "Customer ID",
            "model_name": "Model",
            "prediction_date": "Date",
            "churn_status": "Churn Status",
            "churn_score": "Score",
            "risk_category": "Risk",
        }
    )
    DataTable(display_df)

    st.download_button(
        "Export Prediction History CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="prediction_history.csv",
        mime="text/csv",
    )

SectionHeader("Manage Records")
with GlassCard():
    col_del1, col_del2 = st.columns(2)
    with col_del1:
        del_id = st.number_input("Delete record by ID", min_value=1, step=1, value=1)
        if st.button("Delete Selected Record", type="secondary", width="stretch"):
            def _confirm_single():
                delete_prediction(int(del_id))
                ToastNotification(f"Record #{int(del_id)} deleted", icon="🗑️")

            ConfirmationModal(
                title="Confirm Record Deletion",
                message=f"Are you sure you want to permanently delete prediction record #{int(del_id)}?",
                confirm_label="Delete Record",
                on_confirm=_confirm_single,
                danger=True,
            )

    with col_del2:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        if st.button("Clear All Prediction History", type="secondary", width="stretch"):
            def _confirm_all():
                delete_all_predictions()
                ToastNotification("All prediction history cleared", icon="🧹")

            ConfirmationModal(
                title="Clear Entire Prediction History",
                message="This will permanently delete every stored prediction record from SQLite. This action cannot be undone.",
                confirm_label="Delete All Records",
                on_confirm=_confirm_all,
                danger=True,
            )
