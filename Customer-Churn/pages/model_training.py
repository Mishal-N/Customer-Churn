"""
Page 5 – Advanced Model Training & F1 Optimization Studio
Multi-algorithm classification, imbalanced-learn fold-safe resampling,
validation-only F1 threshold optimization, and automatic best model selection.
"""

import os
import sys
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from components import (
    ChartCard,
    DataTable,
    EmptyState,
    GlassCard,
    LoadingSkeleton,
    MetricCard,
    ModelComparison,
    SectionHeader,
    StatusBadge,
    ToastNotification,
    render_html,
)
from hooks import get_cached_dataset
from layouts import render_dashboard_layout
from src.data_loader import dataset_exists
from src.ml_engine import (
    IMBALANCE_STRATEGIES,
    advanced_models_exist,
    compare_imbalance_strategies,
    get_available_algorithms,
    get_imbalance_availability,
    load_advanced_metrics,
    load_model_config,
    train_and_evaluate_suite,
)
from src.preprocessing import prepare_data
from src.report_generator import generate_pdf_report
from styles.theme import get_tokens
from utilities import esc

theme = render_dashboard_layout(
    title="Model Training",
    subtitle="Multi-model AI classification, class-imbalance comparison, validation F1 threshold optimization & auto-selection.",
    breadcrumb="ML Engine",
)
t = get_tokens(theme)

if not dataset_exists():
    EmptyState(
        title="Dataset Required for Training",
        description="Upload a valid CSV dataset in Dataset Explorer before training models.",
        icon="🧠",
        action_label="Open Dataset Explorer",
        action_page="Dataset Explorer",
        key="train_empty_ds",
    )
    st.stop()

avail_algos = get_available_algorithms()
avail_imb = get_imbalance_availability()
available_names = [n for n, m in avail_algos.items() if m["available"]]
missing_names = [n for n, m in avail_algos.items() if not m["available"]]

# ── Algorithm & Library Readiness Grid ────────────────────────────────────────
SectionHeader(
    "Classification Engine Readiness",
    "Available ML algorithms and optional gradient boosting packages detected in this environment.",
)

with GlassCard(variant="frosted"):
    badges_html = []
    for name, meta in avail_algos.items():
        if meta["available"]:
            badges_html.append(StatusBadge(f"{name} ({meta['package']})", variant="success"))
        else:
            badges_html.append(StatusBadge(f"{name} (optional: {meta['package']} not installed)", variant="neutral"))
    render_html(f"<div style='display:flex; flex-wrap:wrap; gap:8px;'>{''.join(badges_html)}</div>")

# ── Training Configuration Controls ───────────────────────────────────────────
SectionHeader(
    "Training & Optimization Controls",
    "Configure algorithms, fold-safe imbalance handling, hyperparameter tuning, and F1 threshold optimization.",
)

with GlassCard(variant="gradient"):
    c1, c2 = st.columns([2, 1.2])
    with c1:
        selected_algos = st.multiselect(
            "Select Classification Algorithms",
            options=available_names,
            default=available_names,
            help="All selected models are evaluated on the exact same 5-fold stratified CV split.",
        )
    with c2:
        valid_strategies = [s for s in IMBALANCE_STRATEGIES if avail_imb.get(s, False)]
        imbalance_strategy = st.selectbox(
            "Class Imbalance Strategy (Training Folds Only)",
            options=valid_strategies,
            help="Resampling is applied strictly inside training folds via imblearn Pipeline (zero leakage).",
        )

    c3, c4, c5 = st.columns([1.6, 1, 1])
    with c3:
        tune = st.toggle(
            "Enable Hyperparameter Optimization (RandomizedSearchCV)",
            value=True,
            help="Tunes hyperparameters on training folds only; the 20% test set remains untouched.",
        )
    with c4:
        compare_imb_btn = st.button("Compare Imbalance Methods", type="secondary", width="stretch")
    with c5:
        train_btn = st.button("Train & Optimize Models", type="primary", width="stretch")

# ── Imbalance Strategy Benchmark (Training Folds Only) ────────────────────────
if compare_imb_btn:
    with st.spinner("Benchmarking Class Weights, SMOTE, Random Undersampling & SMOTE-Tomek via 5-Fold CV…"):
        try:
            df = get_cached_dataset()
            prep = prepare_data(df)
            imb_df = compare_imbalance_strategies(prep["X_train"], prep["y_train"], algorithm="Random Forest")
            st.session_state["imb_benchmark_df"] = imb_df
            ToastNotification("Imbalance strategy comparison complete", icon="⚖️", immediate=True)
        except Exception as e:
            st.error(f"Imbalance comparison failed: {e}")

if "imb_benchmark_df" in st.session_state:
    SectionHeader(
        "Class Imbalance Strategy Comparison",
        "Genuine 5-Fold Stratified CV positive-class F1-score evaluated on training folds only.",
    )
    imb_df = st.session_state["imb_benchmark_df"]
    c_tbl, c_cht = st.columns([1.1, 1.3])
    with c_tbl:
        DataTable(imb_df)
    with c_cht:
        fig_imb = go.Figure(
            go.Bar(
                x=imb_df["Strategy"],
                y=imb_df["CV F1 Mean"],
                error_y=dict(type="data", array=imb_df["CV F1 Std"], visible=True),
                marker_color=t["primary"],
                text=imb_df["CV F1 Mean"].round(4),
                textposition="outside",
            )
        )
        fig_imb.update_layout(yaxis=dict(range=[0, 1.12], title="CV F1-Score"), margin=dict(l=24, r=16, t=12, b=24))
        ChartCard(fig_imb, "Validation F1 by Resampling Strategy", theme=theme, height=280)

# ── Execute Multi-Model Training ──────────────────────────────────────────────
if train_btn:
    if not selected_algos:
        st.warning("Please select at least one classification algorithm.")
        st.stop()

    with st.spinner("Preparing stratified 80:20 train-test split…"):
        df = get_cached_dataset()
        prep = prepare_data(df)

    progress_bar = st.progress(0)
    status_box = st.empty()
    skel_box = st.empty()
    with skel_box.container():
        LoadingSkeleton(rows=2, height_px=64)

    def _prog(msg: str, pct: int) -> None:
        progress_bar.progress(pct)
        status_box.markdown(
            f"<div style='color:var(--cl-primary); font-weight:600; margin:4px 0;'>{esc(msg)} ({pct}%)</div>",
            unsafe_allow_html=True,
        )

    t0 = time.time()
    try:
        payload = train_and_evaluate_suite(
            prep["X_train"],
            prep["y_train"],
            prep["X_test"],
            prep["y_test"],
            algorithms=selected_algos,
            imbalance_strategy=imbalance_strategy,
            tune=tune,
            progress_callback=_prog,
        )
        skel_box.empty()
        elapsed = time.time() - t0
        st.session_state["advanced_payload"] = payload
        ToastNotification(
            f"Best model: {payload['best_model']} (finished in {elapsed:.1f}s)",
            icon="🏆",
            immediate=True,
        )
    except Exception as e:
        skel_box.empty()
        st.error(f"Training failed: {e}")

# ── Display Saved / Latest Training Results ───────────────────────────────────
payload = st.session_state.get("advanced_payload") or load_advanced_metrics()
cfg = load_model_config()

if payload and payload.get("models"):
    best_name = payload.get("best_model", "")
    models_dict = payload["models"]
    best_entry = models_dict.get(best_name, {})

    SectionHeader(
        "Automatic Best Model Selection",
        "Selected strictly by highest mean Stratified 5-Fold CV positive-class F1-score.",
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        MetricCard("Auto-Selected Best", best_name, delta=best_entry.get("family", ""), delta_variant="primary", icon="🏆", accent_color=t["primary"])
    with k2:
        MetricCard(
            "CV F1-Score",
            f"{best_entry.get('cv_f1_mean', 0):.4f}",
            delta=f"± {best_entry.get('cv_f1_std', 0):.4f}",
            delta_variant="info",
            icon="🔁",
            accent_color=t["info"],
        )
    with k3:
        MetricCard(
            "Val F1 (Optimized)",
            f"{best_entry.get('optimized_val_f1', 0):.4f}",
            delta=f"Default: {best_entry.get('default_val_f1', 0):.4f}",
            delta_variant="success",
            icon="🎛️",
            accent_color=t["success"],
        )
    with k4:
        MetricCard(
            "Optimal Threshold",
            f"{best_entry.get('optimized_threshold', 0.5):.3f}",
            delta=f"Rec: {best_entry.get('val_recall_at_opt', 0):.3f}",
            delta_variant="warning",
            icon="⚖️",
            accent_color=t["warning"],
        )
    with k5:
        MetricCard(
            "Test F1 / ROC-AUC",
            f"{best_entry.get('f1', 0):.4f}",
            delta=f"AUC: {best_entry.get('roc_auc', 0):.4f}",
            delta_variant="primary",
            icon="🎯",
            accent_color=t["primary"],
        )

    SectionHeader("Multi-Model Leaderboard")
    ModelComparison(models_dict, best_model_name=best_name, theme=theme)

    # Threshold Optimization Curve for any trained model
    SectionHeader(
        "F1 Threshold Optimization Analysis",
        "Positive-class validation F1, Precision, and Recall across probability thresholds (computed on OOF training folds).",
    )
    inspected_model = st.selectbox("Inspect Threshold Curve For", list(models_dict.keys()), index=list(models_dict.keys()).index(best_name) if best_name in models_dict else 0)
    m_entry = models_dict[inspected_model]
    curve_df = pd.DataFrame(m_entry.get("threshold_curve", []))
    if not curve_df.empty:
        fig_th = go.Figure()
        fig_th.add_trace(go.Scatter(x=curve_df["threshold"], y=curve_df["f1"], mode="lines+markers", name="Validation F1", line=dict(color=t["primary"], width=2.8)))
        fig_th.add_trace(go.Scatter(x=curve_df["threshold"], y=curve_df["precision"], mode="lines", name="Precision", line=dict(color=t["info"], width=2, dash="dot")))
        fig_th.add_trace(go.Scatter(x=curve_df["threshold"], y=curve_df["recall"], mode="lines", name="Recall", line=dict(color=t["success"], width=2, dash="dash")))
        opt_th = m_entry.get("optimized_threshold", 0.5)
        fig_th.add_vline(x=opt_th, line_dash="dash", line_color=t["warning"], annotation_text=f"Opt {opt_th:.3f}")
        fig_th.update_layout(
            xaxis_title="Classification Probability Threshold",
            yaxis_title="Score",
            yaxis=dict(range=[0, 1.05]),
            margin=dict(l=28, r=16, t=16, b=32),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        ChartCard(
            fig_th,
            title=f"Threshold Optimization Curve — {inspected_model}",
            subtitle=f"Default (0.50) Val F1: {m_entry.get('default_val_f1', 0):.4f} → Optimized ({opt_th:.3f}) Val F1: {m_entry.get('optimized_val_f1', 0):.4f}",
            theme=theme,
            height=340,
        )

    with GlassCard(title="Export Performance Report"):
        if st.button("Generate Performance PDF Report", key="train_pdf_btn", type="secondary"):
            path = generate_pdf_report(metrics=models_dict)
            st.session_state["train_pdf_path"] = path
            ToastNotification("PDF Report Ready", icon="📄", immediate=True)
        if "train_pdf_path" in st.session_state and os.path.exists(st.session_state["train_pdf_path"]):
            with open(st.session_state["train_pdf_path"], "rb") as f:
                st.download_button("Download PDF Report", data=f.read(), file_name="model_evaluation_report.pdf", mime="application/pdf")
else:
    EmptyState(
        title="No Multi-Model Suite Trained Yet",
        description="Click 'Train & Optimize Models' above to run 5-fold CV, threshold optimization, and automatic model selection.",
        icon="🚀",
    )
