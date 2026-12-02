"""
Page 10 – Prediction History
Search, filter, export, and delete stored predictions.
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.database import (
    delete_all_predictions,
    delete_prediction,
    get_all_predictions,
    get_prediction_count,
    initialise_database,
)
from src.ui_helpers import (
    load_brand_css,
    render_page_header,
    render_section_header,
    render_styled_table,
)

load_brand_css()
render_page_header(
    "Prediction History",
    "Search, filter, export, and manage customer churn predictions stored in SQLite.",
)

initialise_database()

total = get_prediction_count()
st.metric("Total Stored Predictions", total)

# ── Filters ───────────────────────────────────────────────────────────────────
render_section_header("Search & Filter")

with st.container(border=True):
    col1, col2, col3 = st.columns(3)
    search_cid = col1.text_input("Search by Customer ID", placeholder="e.g. CUST-1042")
    model_filter = col2.selectbox(
        "Filter by Model",
        ["All", "Linear Regression", "Decision Tree", "Random Forest"],
    )
    risk_filter = col3.selectbox(
        "Filter by Risk",
        ["All", "High Risk", "Medium Risk", "Low Risk"],
    )

# ── Load data ─────────────────────────────────────────────────────────────────
try:
    df = get_all_predictions(
        model_filter=model_filter,
        risk_filter=risk_filter,
        search_customer=search_cid,
    )
except Exception as e:
    st.error(f"Database error: {e}")
    st.stop()

if df.empty:
    st.info("No prediction records match the current filters.")
else:
    st.caption(f"Showing {len(df)} record(s)")
    display_df = df.rename(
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
    render_styled_table(display_df)

    st.download_button(
        "Export Prediction History CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="prediction_history.csv",
        mime="text/csv",
    )

# ── Delete actions ────────────────────────────────────────────────────────────
render_section_header("Manage Records")

with st.container(border=True):
    col_del1, col_del2 = st.columns(2)
    with col_del1:
        del_id = st.number_input("Delete record by ID", min_value=1, step=1, value=1)
        if st.button("Delete Selected Record", type="secondary"):
            try:
                delete_prediction(int(del_id))
                st.success(f"Record {int(del_id)} deleted.")
                st.rerun()
            except Exception as e:
                st.error(f"Delete failed: {e}")

    with col_del2:
        confirm = st.checkbox("Confirm: permanently delete all prediction history.")
        if st.button("Delete All History", type="secondary") and confirm:
            try:
                delete_all_predictions()
                st.success("All prediction history deleted.")
                st.rerun()
            except Exception as e:
                st.error(f"Delete failed: {e}")
