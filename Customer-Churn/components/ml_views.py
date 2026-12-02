"""Reusable ML visualization components: ModelComparison and ConfusionMatrix."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.cards import ChartCard, StatusBadge, render_html
from components.data_display import DataTable
from styles.theme import get_tokens
from utilities.formatters import esc


def ModelComparison(
    models_dict: dict[str, dict[str, Any]],
    best_model_name: str = "",
    theme: str = "light",
) -> None:
    """Render ranked multi-model evaluation table + F1 & training-time comparison chart."""
    t = get_tokens(theme)
    if not models_dict:
        st.info("No model evaluation records available.")
        return

    rows = []
    for name, r in models_dict.items():
        badge_str = "★ Best (Auto)" if name == best_model_name else "Candidate"
        rows.append(
            {
                "Model": name,
                "Status": badge_str,
                "Family": r.get("family", "Classifier"),
                "CV F1 (Mean ± Std)": f"{r.get('cv_f1_mean', 0):.4f} ± {r.get('cv_f1_std', 0):.4f}",
                "Val F1 (Default 0.50)": f"{r.get('default_val_f1', 0):.4f}",
                "Val F1 (Opt)": f"{r.get('optimized_val_f1', 0):.4f}",
                "Opt Threshold": f"{r.get('optimized_threshold', 0.5):.3f}",
                "Test F1": f"{r.get('f1', 0):.4f}",
                "Accuracy": f"{r.get('accuracy', 0):.4f}",
                "Precision": f"{r.get('precision', 0):.4f}",
                "Recall": f"{r.get('recall', 0):.4f}",
                "ROC-AUC": f"{r.get('roc_auc', 0):.4f}",
                "PR-AUC": f"{r.get('pr_auc', 0):.4f}",
                "Time (s)": f"{r.get('training_time_sec', 0):.2f}s",
            }
        )

    df_rank = pd.DataFrame(rows).sort_values("CV F1 (Mean ± Std)", ascending=False).reset_index(drop=True)
    DataTable(df_rank)

    names = list(df_rank["Model"])
    cv_f1 = [models_dict[n].get("cv_f1_mean", 0) for n in names]
    test_f1 = [models_dict[n].get("f1", 0) for n in names]
    roc_auc = [models_dict[n].get("roc_auc", 0) for n in names]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="CV F1 Mean", x=names, y=cv_f1, marker_color=t["primary"], text=[f"{v:.3f}" for v in cv_f1], textposition="outside"))
    fig.add_trace(go.Bar(name="Test F1 (Opt Threshold)", x=names, y=test_f1, marker_color=t["rose_accent"], text=[f"{v:.3f}" for v in test_f1], textposition="outside"))
    fig.add_trace(go.Bar(name="Test ROC-AUC", x=names, y=roc_auc, marker_color=t["info"], text=[f"{v:.3f}" for v in roc_auc], textposition="outside"))
    fig.update_layout(
        barmode="group",
        yaxis=dict(range=[0, 1.15], title="Score"),
        margin=dict(l=28, r=16, t=24, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    ChartCard(
        fig,
        title="Cross-Validation F1, Test F1 & ROC-AUC Ranking",
        subtitle="Best model is automatically selected via Stratified 5-Fold CV positive-class F1-score",
        theme=theme,
        height=370,
    )


def ConfusionMatrix(
    cm: list[list[int]] | np.ndarray,
    model_name: str,
    accent_color: str | None = None,
    theme: str = "light",
    is_best: bool = False,
) -> None:
    """Render an interactive Plotly confusion matrix inside a themed ChartCard."""
    t = get_tokens(theme)
    color = accent_color or (t["primary"] if is_best else t["info"])
    arr = np.array(cm)
    labels = ["Retained", "Churned"]
    fig = go.Figure(
        go.Heatmap(
            z=arr,
            x=labels,
            y=labels,
            colorscale=[[0, t["bg_subtle"]], [1, color]],
            text=arr,
            texttemplate="%{text}",
            showscale=False,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Predicted",
        yaxis_title="Actual",
        margin=dict(l=20, r=16, t=12, b=24),
    )
    sub = "★ Auto-Selected Best Model" if is_best else "Held-out test set counts"
    ChartCard(fig, title=model_name, subtitle=sub, theme=theme, height=255)
