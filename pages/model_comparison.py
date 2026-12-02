"""
Page 6 – Model Comparison
Enterprise-style evaluation dashboard with metrics, curves, confusion matrices, and PDF export.
"""

import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import COLORS, MODEL_COLORS
from src.data_loader import load_dataset
from src.evaluate_models import (
    best_model,
    build_comparison_table,
    evaluate_all_models,
)
from src.preprocessing import prepare_data
from src.report_generator import generate_pdf_report
from src.train_models import load_model, models_exist
from src.ui_helpers import (
    load_brand_css,
    render_html,
    render_page_header,
    render_section_header,
    render_styled_table,
)

load_brand_css()
render_page_header(
    "Model Comparison",
    "Evaluate and compare Linear Regression, Decision Tree, and Random Forest on the unseen 20% test set.",
)

if not models_exist():
    st.warning("No trained models found. Please train the models first on the **Model Training** page.")
    st.stop()

# ── Load evaluation results ───────────────────────────────────────────────────
if "eval_results" not in st.session_state:
    with st.spinner("Loading models and evaluating on test set …"):
        try:
            df = load_dataset()
            prep = prepare_data(df)
            pipelines = {
                "Linear Regression": load_model("Linear Regression"),
                "Decision Tree": load_model("Decision Tree"),
                "Random Forest": load_model("Random Forest"),
            }
            eval_results = evaluate_all_models(pipelines, prep["X_test"], prep["y_test"])
            st.session_state["eval_results"] = eval_results
            st.session_state["prep"] = prep
        except Exception as e:
            st.error(f"Error loading models: {e}")
            st.stop()

results = st.session_state["eval_results"]
MODEL_NAMES = ["Linear Regression", "Decision Tree", "Random Forest"]
COLORS_LIST = [
    MODEL_COLORS["Linear Regression"],
    MODEL_COLORS["Decision Tree"],
    MODEL_COLORS["Random Forest"],
]

# ── Best Model Highlight & Metric Selector ────────────────────────────────────
render_section_header(
    "Performance Summary",
    "Select an evaluation metric to highlight the top-performing model on the test set.",
)

sel_col, card_col = st.columns([1, 2])
with sel_col:
    metric_choice = st.selectbox(
        "Primary Evaluation Metric",
        ["f1", "roc_auc", "accuracy", "precision", "recall"],
        format_func=lambda m: {
            "f1": "F1-Score",
            "roc_auc": "ROC-AUC",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
        }[m],
    )

best = best_model(results, metric_choice)
best_val = float(results[best].get(metric_choice, 0))
best_color = MODEL_COLORS.get(best, COLORS["primary_burgundy"])

with card_col:
    render_html(
        f"""
        <div class='churnlens-card' style='border-left: 4px solid {best_color} !important; padding:14px 20px !important;'>
            <div style='font-size:0.78rem; color:#795D5D; text-transform:uppercase; font-weight:600;'>
                Top Performing Model ({metric_choice.upper()})
            </div>
            <div style='display:flex; justify-content:space-between; align-items:baseline; margin-top:4px;'>
                <span style='font-size:1.3rem; font-weight:700; color:{best_color};'>{best}</span>
                <span style='font-size:1.45rem; font-weight:700; color:#351417;'>{best_val:.4f}</span>
            </div>
        </div>
        """
    )

# ── Comparison Table ──────────────────────────────────────────────────────────
table = build_comparison_table(results)
render_styled_table(table)

# ── Target Check Metric Cards ─────────────────────────────────────────────────
t1, t2, t3 = st.columns(3)
f1_pass = sum(1 for n in MODEL_NAMES if results.get(n, {}).get("f1", 0) >= 0.75)
auc_pass = sum(1 for n in MODEL_NAMES if results.get(n, {}).get("roc_auc", 0) >= 0.82)
t1.metric("Best F1-Score", f"{max(results.get(n, {}).get('f1', 0) for n in MODEL_NAMES):.4f}")
t2.metric("Best ROC-AUC", f"{max(results.get(n, {}).get('roc_auc', 0) for n in MODEL_NAMES):.4f}")
t3.metric("Targets Met (F1>0.75 / AUC>0.82)", f"{f1_pass}/{len(MODEL_NAMES)} · {auc_pass}/{len(MODEL_NAMES)}")

# ── Curves (2-column white chart cards) ───────────────────────────────────────
render_section_header(
    "ROC & Precision-Recall Curves",
    "Discrimination and precision-recall trade-offs evaluated on continuous test scores.",
)

col_roc, col_pr = st.columns(2)

with col_roc:
    with st.container(border=True):
        st.markdown(
            "<div class='chart-card-title'>ROC-AUC Comparison Curve</div>"
            "<div class='chart-card-sub'>True positive rate vs. false positive rate</div>",
            unsafe_allow_html=True,
        )
        fig_roc = go.Figure()
        for name, color in zip(MODEL_NAMES, COLORS_LIST):
            r = results.get(name, {})
            fig_roc.add_trace(
                go.Scatter(
                    x=r.get("fpr", [0, 1]),
                    y=r.get("tpr", [0, 1]),
                    mode="lines",
                    name=f"{name} ({r.get('roc_auc', 0):.3f})",
                    line=dict(color=color, width=2.5),
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Baseline (0.500)",
                line=dict(color="#795D5D", dash="dash", width=1.5),
            )
        )
        fig_roc.update_layout(
            height=360,
            xaxis=dict(title="False Positive Rate", gridcolor=COLORS["borders"]),
            yaxis=dict(title="True Positive Rate", gridcolor=COLORS["borders"]),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=COLORS["primary_text"], family="Inter, sans-serif"),
            margin=dict(l=32, r=16, t=16, b=32),
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

with col_pr:
    with st.container(border=True):
        st.markdown(
            "<div class='chart-card-title'>Precision-Recall Curve</div>"
            "<div class='chart-card-sub'>Precision vs. recall across classification thresholds</div>",
            unsafe_allow_html=True,
        )
        fig_pr = go.Figure()
        for name, color in zip(MODEL_NAMES, COLORS_LIST):
            r = results.get(name, {})
            fig_pr.add_trace(
                go.Scatter(
                    x=r.get("recall_curve", [0, 1]),
                    y=r.get("precision_curve", [1, 0]),
                    mode="lines",
                    name=name,
                    line=dict(color=color, width=2.5),
                )
            )
        fig_pr.update_layout(
            height=360,
            xaxis=dict(title="Recall", gridcolor=COLORS["borders"]),
            yaxis=dict(title="Precision", gridcolor=COLORS["borders"]),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=COLORS["primary_text"], family="Inter, sans-serif"),
            margin=dict(l=32, r=16, t=16, b=32),
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_pr, use_container_width=True)

# ── Metric Comparison Bar Chart ───────────────────────────────────────────────
render_section_header(
    "Metric Breakdown by Model",
    "Side-by-side comparison across Accuracy, Precision, Recall, F1-Score, and ROC-AUC.",
)

with st.container(border=True):
    metrics_to_plot = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    fig_bar = go.Figure()
    for name, color in zip(MODEL_NAMES, COLORS_LIST):
        vals = [results.get(name, {}).get(k, 0) for k in metrics_to_plot]
        fig_bar.add_trace(
            go.Bar(
                name=name,
                x=metric_labels,
                y=vals,
                marker_color=color,
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
            )
        )
    fig_bar.update_layout(
        barmode="group",
        height=370,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["primary_text"], family="Inter, sans-serif"),
        yaxis=dict(range=[0, 1.12], title="Score", gridcolor=COLORS["borders"]),
        xaxis=dict(showgrid=False),
        margin=dict(l=32, r=16, t=24, b=32),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# ── Confusion Matrices ────────────────────────────────────────────────────────
render_section_header(
    "Confusion Matrices",
    "Actual vs. predicted classifications on the held-out test set.",
)

cols = st.columns(3)
for col_w, name, color in zip(cols, MODEL_NAMES, COLORS_LIST):
    r = results.get(name, {})
    cm = np.array(r.get("confusion_matrix", [[0, 0], [0, 0]]))
    labels = ["Retained", "Churned"]
    with col_w:
        with st.container(border=True):
            st.markdown(f"<div class='chart-card-title'>{name}</div>", unsafe_allow_html=True)
            fig_cm = go.Figure(
                go.Heatmap(
                    z=cm,
                    x=labels,
                    y=labels,
                    colorscale=[[0, "#FFF9F7"], [1, color]],
                    text=cm,
                    texttemplate="%{text}",
                    showscale=False,
                )
            )
            fig_cm.update_layout(
                height=260,
                xaxis_title="Predicted",
                yaxis_title="Actual",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=COLORS["primary_text"], size=11),
                margin=dict(l=20, r=16, t=12, b=24),
            )
            st.plotly_chart(fig_cm, use_container_width=True)

# ── Classification Reports & PDF Export ───────────────────────────────────────
render_section_header("Classification Reports & Export")
for name in MODEL_NAMES:
    r = results.get(name, {})
    report = r.get("classification_report", {})
    if report:
        with st.expander(f"{name} – Detailed Classification Report"):
            report_df = pd.DataFrame(report).transpose().round(3).reset_index().rename(columns={"index": "Class"})
            render_styled_table(report_df)

with st.container(border=True):
    col_pdf1, col_pdf2 = st.columns([3, 1])
    with col_pdf1:
        st.markdown(
            "<div class='chart-card-title'>PDF Model Evaluation Report</div>"
            "<div class='chart-card-sub'>Generate a formatted multi-page PDF summary with actual test-set metrics.</div>",
            unsafe_allow_html=True,
        )
    with col_pdf2:
        if st.button("Generate PDF Report", type="primary", use_container_width=True):
            with st.spinner("Generating PDF report …"):
                try:
                    path = generate_pdf_report(metrics=results)
                    st.session_state["pdf_report_path"] = path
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
