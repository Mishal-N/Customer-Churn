"""
Page 6 – Model Comparison Dashboard
Interactive multi-model ranking, ROC & PR curves, confusion matrices, training-time chart, and PDF export.
"""

import os
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from components import (
    ChartCard,
    ConfusionMatrix,
    DataTable,
    EmptyState,
    GlassCard,
    MetricCard,
    ModelComparison,
    SectionHeader,
    StatusBadge,
    ToastNotification,
    render_html,
)
from hooks import get_cached_dataset
from layouts import render_dashboard_layout
from src.evaluate_models import best_model, build_comparison_table, evaluate_all_models
from src.ml_engine import load_advanced_metrics
from src.preprocessing import prepare_data
from src.report_generator import generate_pdf_report
from src.train_models import load_model, models_exist
from styles.theme import get_tokens
from utilities import esc

theme = render_dashboard_layout(
    title="Model Comparison",
    subtitle="Evaluate all trained algorithms on positive-class F1, Precision, Recall, ROC-AUC, PR-AUC, and runtime.",
    breadcrumb="Evaluation",
)
t = get_tokens(theme)

adv_payload = load_advanced_metrics()
use_advanced = bool(adv_payload and adv_payload.get("models"))

if not use_advanced and not models_exist():
    EmptyState(
        title="No Trained Models Found",
        description="Train models in Model Training to view comparative test-set performance.",
        icon="📊",
        action_label="Go to Model Training",
        action_page="Model Training",
        key="cmp_empty_models",
    )
    st.stop()

if use_advanced:
    results = adv_payload["models"]
    auto_best = adv_payload.get("best_model", "")
    model_names = list(results.keys())
else:
    if "eval_results" not in st.session_state:
        with st.spinner("Evaluating saved models on test set…"):
            df = get_cached_dataset()
            prep = prepare_data(df)
            pipelines = {
                "Linear Regression": load_model("Linear Regression"),
                "Decision Tree": load_model("Decision Tree"),
                "Random Forest": load_model("Random Forest"),
            }
            st.session_state["eval_results"] = evaluate_all_models(pipelines, prep["X_test"], prep["y_test"])
    results = st.session_state["eval_results"]
    model_names = ["Linear Regression", "Decision Tree", "Random Forest"]
    auto_best = best_model(results, "f1")

palette = [t["primary"], t["info"], t["success"], t["warning"], t["rose_accent"], t["danger"], "#8B5CF6", "#06B6D4", "#EC4899"]
color_lookup = {name: palette[i % len(palette)] for i, name in enumerate(model_names)}

# ── Best Model Spotlight ──────────────────────────────────────────────────────
SectionHeader(
    "Best Model & Metric Spotlight",
    "Compare models across key evaluation metrics; auto-selection uses Stratified CV positive-class F1.",
)

sel_col, card_col = st.columns([1, 2.2])
with sel_col:
    metric_choice = st.selectbox(
        "Highlight Metric",
        ["f1", "roc_auc", "accuracy", "precision", "recall"],
        format_func=lambda m: {
            "f1": "F1-Score (Churn = Yes)",
            "roc_auc": "ROC-AUC",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
        }[m],
    )

top_by_metric = max(model_names, key=lambda n: results.get(n, {}).get(metric_choice, 0))
top_val = float(results[top_by_metric].get(metric_choice, 0))
top_color = color_lookup.get(top_by_metric, t["primary"])

with card_col:
    best_badge = StatusBadge(f"Auto-Selected Best: {auto_best}", "primary") if auto_best else ""
    render_html(
        f"""
        <div class='cl-stat-card' style='border-left: 4px solid {top_color};'>
            <div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>
                <span class='cl-stat-label'>Top Model by {esc(metric_choice.upper())}</span>
                {best_badge}
            </div>
            <div style='display:flex; justify-content:space-between; align-items:baseline; margin-top:8px;'>
                <span style='font-size:1.35rem; font-weight:700; color:{top_color};'>{esc(top_by_metric)}</span>
                <span style='font-size:1.65rem; font-weight:700; color:var(--cl-text-primary);'>{top_val:.4f}</span>
            </div>
        </div>
        """
    )

if use_advanced:
    ModelComparison(results, best_model_name=auto_best, theme=theme)
else:
    DataTable(build_comparison_table(results))

# ── ROC & Precision-Recall Curves ─────────────────────────────────────────────
SectionHeader("ROC & Precision-Recall Curves")
col_roc, col_pr = st.columns(2)

with col_roc:
    fig_roc = go.Figure()
    for name in model_names:
        r = results[name]
        fig_roc.add_trace(
            go.Scatter(
                x=r.get("fpr", [0, 1]),
                y=r.get("tpr", [0, 1]),
                mode="lines",
                name=f"{name} ({r.get('roc_auc', 0):.3f})",
                line=dict(color=color_lookup[name], width=2.5 if name == auto_best else 1.9),
            )
        )
    fig_roc.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random (0.500)", line=dict(color=t["text_secondary"], dash="dash", width=1.4))
    )
    fig_roc.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        margin=dict(l=30, r=16, t=12, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=-0.34, xanchor="center", x=0.5),
    )
    ChartCard(fig_roc, "ROC-AUC Comparison Curve", "Discrimination across all probability thresholds", theme=theme, height=380)

with col_pr:
    fig_pr = go.Figure()
    for name in model_names:
        r = results[name]
        fig_pr.add_trace(
            go.Scatter(
                x=r.get("recall_curve", [0, 1]),
                y=r.get("precision_curve", [1, 0]),
                mode="lines",
                name=f"{name} ({r.get('pr_auc', r.get('roc_auc', 0)):.3f})",
                line=dict(color=color_lookup[name], width=2.5 if name == auto_best else 1.9),
            )
        )
    fig_pr.update_layout(
        xaxis_title="Recall",
        yaxis_title="Precision",
        margin=dict(l=30, r=16, t=12, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=-0.34, xanchor="center", x=0.5),
    )
    ChartCard(fig_pr, "Precision-Recall Curve", "Positive-class precision vs. recall trade-off", theme=theme, height=380)

# ── Training Time & Accuracy/Precision/Recall Comparison ──────────────────────
if use_advanced:
    c_m1, c_m2 = st.columns(2)
    with c_m1:
        fig_apr = go.Figure()
        for metric_k, lbl, col in [
            ("accuracy", "Accuracy", t["info"]),
            ("precision", "Precision", t["warning"]),
            ("recall", "Recall", t["success"]),
        ]:
            fig_apr.add_trace(
                go.Bar(
                    name=lbl,
                    x=model_names,
                    y=[results[n].get(metric_k, 0) for n in model_names],
                    marker_color=col,
                )
            )
        fig_apr.update_layout(barmode="group", yaxis=dict(range=[0, 1.12], title="Score"), margin=dict(l=24, r=16, t=16, b=36))
        ChartCard(fig_apr, "Accuracy, Precision & Recall Comparison", theme=theme, height=340)

    with c_m2:
        fig_time = go.Figure(
            go.Bar(
                x=model_names,
                y=[results[n].get("training_time_sec", 0) for n in model_names],
                marker_color=[color_lookup[n] for n in model_names],
                text=[f"{results[n].get('training_time_sec', 0):.2f}s" for n in model_names],
                textposition="outside",
            )
        )
        fig_time.update_layout(yaxis_title="Training & CV Time (s)", margin=dict(l=24, r=16, t=16, b=36))
        ChartCard(fig_time, "Training Time Comparison", "Includes 5-fold CV & tuning duration", theme=theme, height=340)

# ── Confusion Matrices Grid ───────────────────────────────────────────────────
SectionHeader("Confusion Matrices", "Held-out 20% test-set predictions at optimized thresholds.")
for start in range(0, len(model_names), 3):
    chunk = model_names[start : start + 3]
    cols_cm = st.columns(len(chunk))
    for col_w, name in zip(cols_cm, chunk):
        with col_w:
            ConfusionMatrix(
                results[name].get("confusion_matrix", [[0, 0], [0, 0]]),
                model_name=name,
                accent_color=color_lookup[name],
                theme=theme,
                is_best=(name == auto_best),
            )

# ── Classification Reports & PDF Export ───────────────────────────────────────
SectionHeader("Classification Reports & Export")
for name in model_names:
    report = results[name].get("classification_report", {})
    if report:
        with st.expander(f"{name} – Detailed Classification Report"):
            report_df = pd.DataFrame(report).transpose().round(3).reset_index().rename(columns={"index": "Class"})
            DataTable(report_df)

with GlassCard(
    title="PDF Model Evaluation Report",
    subtitle="Generate a formatted multi-page PDF summary with actual test-set metrics.",
):
    col_pdf1, col_pdf2 = st.columns([3, 1])
    with col_pdf2:
        if st.button("Generate PDF Report", type="primary", width="stretch"):
            with st.spinner("Generating PDF report…"):
                try:
                    path = generate_pdf_report(metrics=results)
                    st.session_state["pdf_report_path"] = path
                    ToastNotification("PDF report generated", icon="📄", immediate=True)
                except Exception as e:
                    st.error(f"Report generation failed: {e}")

    if "pdf_report_path" in st.session_state and os.path.exists(st.session_state["pdf_report_path"]):
        with open(st.session_state["pdf_report_path"], "rb") as f:
            st.download_button(
                "Download PDF Report",
                data=f.read(),
                file_name="model_evaluation_report.pdf",
                mime="application/pdf",
            )
