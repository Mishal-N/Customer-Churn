"""
app.py – ChurnLens Streamlit entry point & modular navigation shell.
Run with: streamlit run app.py
"""

import logging
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from components.sidebar import render_sidebar
from config import DATABASE_DIR, MODELS_DIR, REPORTS_DIR
from hooks.use_session import get_theme, init_app_state, is_sidebar_collapsed
from src.database import initialise_database
from styles.css import inject_styles

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

for d in [MODELS_DIR, REPORTS_DIR, DATABASE_DIR]:
    os.makedirs(d, exist_ok=True)

st.set_page_config(
    page_title="ChurnLens – Subscription Retention Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_app_state()
inject_styles(theme=get_theme(), sidebar_collapsed=is_sidebar_collapsed())

try:
    initialise_database()
except Exception as e:
    st.warning(f"Database initialisation warning: {e}")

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

st.session_state["_cl_nav_items"] = NAV_ITEMS
st.session_state["_cl_pages_map"] = {
    label: page_obj for page_obj, (label, _path, _key) in zip(pages, NAV_ITEMS)
}

current_page = st.navigation(pages, position="hidden")

render_sidebar(pages=pages, nav_items=NAV_ITEMS, current_page=current_page)

current_page.run()
