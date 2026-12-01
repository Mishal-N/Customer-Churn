"""
app.py – ChurnLens Streamlit entry point & unified navigation shell.
Run with: streamlit run app.py
"""

import logging
import os
import sys

import streamlit as st

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DATABASE_DIR, MODELS_DIR, REPORTS_DIR
from src.database import initialise_database
from src.ui_helpers import load_brand_css, render_html

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

# ── Ensure directories ────────────────────────────────────────────────────────
for d in [MODELS_DIR, REPORTS_DIR, DATABASE_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnLens – Subscription Retention Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load ChurnLens light-theme CSS ────────────────────────────────────────────
load_brand_css()

# ── Initialise SQLite database ────────────────────────────────────────────────
try:
    initialise_database()
except Exception as e:
    st.warning(f"Database initialisation warning: {e}")

# ── Define pages (single unified ChurnLens navigation) ────────────────────────
# Each tuple: (Display Label, File Path, CSS Key for Lucide SVG icon)
NAV_ITEMS = [
    ("Home Dashboard", "pages/dashboard.py", "nav_home"),
    ("Dataset Explorer", "pages/dataset_explorer.py", "nav_dataset"),
    ("Preprocessing", "pages/preprocessing.py", "nav_prep"),
    ("Exploratory Analysis", "pages/eda.py", "nav_eda"),
    ("Model Training", "pages/model_training.py", "nav_train"),
    ("Model Comparison", "pages/model_comparison.py", "nav_compare"),
    ("Feature Importance", "pages/feature_importance.py", "nav_fi"),
    ("Churn Prediction", "pages/churn_prediction.py", "nav_predict"),
    ("Retention Actions", "pages/retention.py", "nav_retention"),
    ("Prediction History", "pages/prediction_history.py", "nav_history"),
    ("About Project", "pages/about.py", "nav_about"),
]

pages = [
    st.Page(path, title=label, default=(idx == 0))
    for idx, (label, path, _key) in enumerate(NAV_ITEMS)
]

current_page = st.navigation(pages, position="hidden")

# ── Custom Burgundy Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    render_html(
        """
        <div class='sidebar-brand'>
            <div class='sidebar-brand-row'>
                <span class='sidebar-logo-mark'>
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none"
                         stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M3 3v18h18"/>
                        <path d="M18 17V9"/>
                        <path d="M13 17V5"/>
                        <path d="M8 17v-3"/>
                    </svg>
                </span>
                <div>
                    <div class='sidebar-brand-title'>ChurnLens</div>
                    <div class='sidebar-brand-sub'>Subscription Retention Analytics</div>
                </div>
            </div>
        </div>
        <div class='sidebar-nav-label'>Workspace</div>
        """
    )

    for page_obj, (label, _path, btn_key) in zip(pages, NAV_ITEMS):
        is_active = current_page == page_obj
        btn_type = "primary" if is_active else "secondary"
        if st.button(
            label,
            key=btn_key,
            type=btn_type,
            use_container_width=True,
        ):
            st.switch_page(page_obj)

# ── Run active page ───────────────────────────────────────────────────────────
current_page.run()
