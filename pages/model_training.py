"""
Page 5 – Model Training
Professional training interface for Linear Regression, Decision Tree, and Random Forest.
"""

import os
import sys
import time

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    DT_MODEL_PATH,
    DT_PARAM_GRID,
    LR_MODEL_PATH,
    MODEL_COLORS,
    RF_MODEL_PATH,
    RF_PARAM_GRID,
)
from src.data_loader import dataset_exists, load_dataset
from src.evaluate_models import build_comparison_table, evaluate_all_models, load_metrics
from src.preprocessing import fit_and_save_preprocessor, prepare_data
from src.train_models import (
    load_metadata,
    models_exist,
    train_all_models,
    train_decision_tree,
    train_linear_regression,
    train_random_forest,
)
from src.ui_helpers import (
    load_brand_css,
    render_html,
    render_page_header,
    render_section_header,
    render_styled_table,
)

load_brand_css()
render_page_header(
    "Model Training",
    "Train, tune, and persist the three comparative models on the stratified 80% training set.",
)

if not dataset_exists():
    st.warning("Please upload the dataset first on the **Dataset Explorer** page.")
    st.stop()

meta = load_metadata()

# ── Training Controls ─────────────────────────────────────────────────────────
render_section_header(
    "Training Controls",
    "Run full pipeline training or retrain individual models with optional GridSearchCV tuning.",
)

with st.container(border=True):
    ctrl_col1, ctrl_col2 = st.columns([3, 1])
    with ctrl_col1:
        tune = st.checkbox(
            "Enable Hyperparameter Tuning (5-Fold Stratified GridSearchCV)",
            value=True,
            help="Optimises Decision Tree and Random Forest parameters using training data only.",
        )
        st.caption(
            "All models share the exact same 80:20 stratified split and leakage-free preprocessing pipeline."
        )
    with ctrl_col2:
        train_all_btn = st.button("Train All Models", type="primary", use_container_width=True)

# ── Full Training Action ──────────────────────────────────────────────────────
if train_all_btn:
    with st.spinner("Loading and preparing dataset …"):
        try:
            df = load_dataset()
            prep = prepare_data(df)
        except Exception as e:
            st.error(f"Data preparation error: {e}")
            st.stop()

    progress_bar = st.progress(0)
    status_text = st.empty()

    def _progress_callback(msg: str, pct: int):
        progress_bar.progress(pct)
        status_text.markdown(
            f"<div style='color:#8E1523; font-weight:600; margin:4px 0;'>{msg} ({pct}%)</div>",
            unsafe_allow_html=True,
        )

    t0 = time.time()
    try:
        result = train_all_models(
            prep["X_train"],
            prep["y_train"],
            tune=tune,
            progress_callback=_progress_callback,
        )
        elapsed = time.time() - t0
        progress_bar.progress(100)
        status_text.markdown(
            f"<div style='color:#8E1523; font-weight:700;'>Training completed in {elapsed:.1f}s.</div>",
            unsafe_allow_html=True,
        )

        pipelines = {
            "Linear Regression": result["lr_pipeline"],
            "Decision Tree": result["dt_pipeline"],
            "Random Forest": result["rf_pipeline"],
        }
        with st.spinner("Evaluating models on the unseen test set …"):
            eval_results = evaluate_all_models(pipelines, prep["X_test"], prep["y_test"])
            st.session_state["eval_results"] = eval_results
            st.session_state["prep"] = prep

        st.success(f"All three models trained and evaluated in {elapsed:.1f} seconds.")
        meta = load_metadata()
    except Exception as e:
        st.error(f"Training failed: {e}")

# ── Three Model Cards ─────────────────────────────────────────────────────────
render_section_header(
    "Model Suite",
    "Architecture, training status, hyperparameters, and individual training triggers.",
)

model_cards = [
    {
        "name": "Linear Regression",
        "type": "Regression Baseline",
        "accent": MODEL_COLORS["Linear Regression"],
        "path": LR_MODEL_PATH,
        "desc": "Ordinary least squares regression baseline. Output is clipped to [0, 1] and thresholded at 0.5.",
        "hp_info": "No hyperparameters tuned (OLS baseline). Outputs regression scores, not calibrated probabilities.",
        "cv_info": f"CV R²: {meta['lr_cv_r2_mean']:.4f}" if "lr_cv_r2_mean" in meta else "CV R²: —",
        "btn_key": "train_lr_btn",
    },
    {
        "name": "Decision Tree",
        "type": "Interpretable Classifier",
        "accent": MODEL_COLORS["Decision Tree"],
        "path": DT_MODEL_PATH,
        "desc": "Rule-based decision tree classifier using class_weight='balanced' and predict_proba scoring.",
        "hp_info": (
            f"Best: {meta['dt_best_params']}"
            if meta.get("dt_best_params")
            else f"Grid: max_depth {DT_PARAM_GRID['classifier__max_depth']}, criterion {DT_PARAM_GRID['classifier__criterion']}"
        ),
        "cv_info": f"CV F1: {meta['dt_cv_f1_mean']:.4f}" if "dt_cv_f1_mean" in meta else "CV F1: —",
        "btn_key": "train_dt_btn",
    },
    {
        "name": "Random Forest",
        "type": "Ensemble Classifier",
        "accent": MODEL_COLORS["Random Forest"],
        "path": RF_MODEL_PATH,
        "desc": "Bagged ensemble of decision trees using class_weight='balanced' for robust churn probability estimation.",
        "hp_info": (
            f"Best: {meta['rf_best_params']}"
            if meta.get("rf_best_params")
            else f"Grid: n_estimators {RF_PARAM_GRID['classifier__n_estimators']}, max_depth {RF_PARAM_GRID['classifier__max_depth']}"
        ),
        "cv_info": f"CV F1: {meta['rf_cv_f1_mean']:.4f}" if "rf_cv_f1_mean" in meta else "CV F1: —",
        "btn_key": "train_rf_btn",
    },
]

cols = st.columns(3)
triggered_single = None

for col, card in zip(cols, model_cards):
    is_trained = os.path.exists(card["path"])
    status_text_badge = "Trained" if is_trained else "Not Trained"
    with col:
        with st.container(border=True):
            render_html(
                f"""
                <div style='border-top: 3px solid {card["accent"]}; padding-top: 10px;'>
                    <div style='display:flex; justify-content:space-between; align-items:center;'>
                        <span style='font-size:1.04rem; font-weight:700; color:{card["accent"]};'>{card["name"]}</span>
                        <span class='status-pill' style='font-size:0.72rem; padding:3px 9px;'>{status_text_badge}</span>
                    </div>
                    <div style='font-size:0.8rem; color:#795D5D; margin:4px 0 10px 0;'>{card["type"]} · {card["cv_info"]}</div>
                    <p style='font-size:0.87rem; color:#351417; margin-bottom:10px;'>{card["desc"]}</p>
                    <div style='background:#FFF9F7; border:1px solid #F0D9D5; border-radius:8px; padding:8px 10px; font-size:0.78rem; color:#795D5D; margin-bottom:12px;'>
                        <strong style='color:#351417;'>Hyperparameters:</strong><br>{card["hp_info"]}
                    </div>
                </div>
                """
            )
            if st.button(f"Train {card['name']}", key=card["btn_key"], type="secondary", use_container_width=True):
                triggered_single = card["name"]

# Handle individual model training
if triggered_single:
    t0 = time.time()
    try:
        with st.spinner(f"Training {triggered_single} …"):
            df = load_dataset()
            prep = prepare_data(df)
            preprocessor = fit_and_save_preprocessor(prep["X_train"])
            if triggered_single == "Linear Regression":
                train_linear_regression(prep["X_train"], prep["y_train"], preprocessor)
            elif triggered_single == "Decision Tree":
                train_decision_tree(prep["X_train"], prep["y_train"], preprocessor, tune=tune)
            elif triggered_single == "Random Forest":
                train_random_forest(prep["X_train"], prep["y_train"], preprocessor, tune=tune)
        elapsed = time.time() - t0
        st.success(f"{triggered_single} trained successfully in {elapsed:.1f}s.")
        if models_exist():
            from src.train_models import load_model
            pipelines = {
                "Linear Regression": load_model("Linear Regression"),
                "Decision Tree": load_model("Decision Tree"),
                "Random Forest": load_model("Random Forest"),
            }
            st.session_state["eval_results"] = evaluate_all_models(
                pipelines, prep["X_test"], prep["y_test"]
            )
    except Exception as e:
        st.error(f"{triggered_single} training failed: {e}")

# ── Quick Performance Summary & Model Comparison Table ────────────────────────
saved_metrics = st.session_state.get("eval_results") or load_metrics()
if saved_metrics:
    render_section_header(
        "Quick Performance Summary",
        "Actual unseen test-set evaluation metrics across all trained models.",
    )
    render_styled_table(build_comparison_table(saved_metrics))
