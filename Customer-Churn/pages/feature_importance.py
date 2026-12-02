"""
Page 7 – Feature Importance & Explainability
Supports native tree/linear importance, Permutation Importance, and optional SHAP explanations.
"""

import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from components import ChartCard, DataTable, EmptyState, GlassCard, SectionHeader, StatusBadge, render_html
from hooks import get_cached_dataset
from layouts import render_dashboard_layout
from src.feature_importance import (
    business_interpretation,
    compute_permutation_importance,
    get_model_importance,
    get_shap_values,
    save_feature_importance,
    top_n_features,
)
from src.ml_engine import list_selectable_models, load_classifier
from src.preprocessing import prepare_data
from src.train_models import models_exist
from styles.theme import get_tokens
from utilities import clean_feature_label

theme = render_dashboard_layout(
    title="Feature Importance",
    subtitle="Inspect global feature importances, model-agnostic permutation importance, and SHAP insights.",
    breadcrumb="Explainability",
)
t = get_tokens(theme)

selectable = list_selectable_models()
if not selectable and not models_exist():
    EmptyState(
        title="No Trained Models Found",
        description="Train the models first in Model Training to inspect feature importances.",
        icon="🔍",
        action_label="Open Model Training",
        action_page="Model Training",
        key="fi_empty_models",
    )
    st.stop()


def _horizontal_bar_chart(df: pd.DataFrame, value_col: str, color: str, n: int = 10) -> go.Figure:
    top = df.head(n).copy()
    top["DisplayFeature"] = top["Feature"].apply(clean_feature_label)
    fig = go.Figure(
        go.Bar(
            x=top[value_col],
            y=top["DisplayFeature"],
            orientation="h",
            marker_color=color,
            text=top[value_col].round(4),
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        xaxis=dict(title=value_col),
        yaxis=dict(autorange="reversed", automargin=True, showgrid=False),
        margin=dict(l=16, r=56, t=12, b=32),
    )
    return fig


SectionHeader(
    "Model Explainability Explorer",
    "Compare native model weights/Gini importances, permutation importance, and SHAP (when available).",
)

c_sel1, c_sel2 = st.columns([1.6, 1.4])
with c_sel1:
    selected = st.selectbox("Select Trained Model", selectable)
with c_sel2:
    method = st.selectbox(
        "Explanation Method",
        ["Model Native Importance", "Permutation Importance (Test F1)", "SHAP Values (Optional)"],
    )

try:
    pipeline = load_classifier(selected)
except Exception as e:
    st.error(f"Could not load model '{selected}': {e}")
    st.stop()

df_ds = get_cached_dataset()
prep = prepare_data(df_ds) if df_ds is not None else None

if method == "Permutation Importance (Test F1)":
    if prep is None:
        st.warning("Dataset required for permutation importance.")
        st.stop()
    with st.spinner("Computing permutation importance on held-out test set…"):
        fi_df = compute_permutation_importance(pipeline, prep["X_test"], prep["y_test"], n_repeats=5)
    val_col = "Importance"
    note = "Model-agnostic F1 drop when each raw feature is randomly shuffled on the test set."
elif method == "SHAP Values (Optional)":
    if prep is None:
        st.warning("Dataset required for SHAP analysis.")
        st.stop()
    shap_vals, _exp, feat_names = get_shap_values(pipeline, prep["X_test"].head(80), selected)
    if shap_vals is None:
        render_html(
            f"<div class='info-box'>{StatusBadge('SHAP Not Installed', 'info')} "
            "The optional `shap` package is not installed or unsupported for this estimator. "
            "Showing Permutation Importance instead.</div>"
        )
        fi_df = compute_permutation_importance(pipeline, prep["X_test"], prep["y_test"], n_repeats=5)
        val_col = "Importance"
        note = "Fallback: Permutation Importance (mean F1 decrease)."
    else:
        mean_abs = np.abs(shap_vals).mean(axis=0)
        fi_df = pd.DataFrame({"Feature": feat_names, "Importance": mean_abs}).sort_values("Importance", ascending=False).reset_index(drop=True)
        val_col = "Importance"
        note = "Mean absolute SHAP contribution across test samples."
else:
    X_e = prep["X_test"] if prep else None
    y_e = prep["y_test"] if prep else None
    fi_df, val_col = get_model_importance(pipeline, X_eval=X_e, y_eval=y_e)
    note = f"Native feature importance / coefficients extracted from {selected}."

save_feature_importance(fi_df, selected.replace("(", "").replace(")", "").replace(" ", "_"))

col_chart, col_table = st.columns([3, 2])
with col_chart:
    ChartCard(
        _horizontal_bar_chart(fi_df, val_col, t["primary"], n=10),
        title=f"Top 10 Features — {selected}",
        subtitle=note,
        theme=theme,
        height=400,
    )

with col_table:
    with GlassCard(title="Top 10 Feature Rankings", subtitle="Ordered by influence magnitude"):
        top10_display = top_n_features(fi_df, 10, value_col=val_col).copy()
        top10_display.insert(0, "Rank", range(1, len(top10_display) + 1))
        top10_display["Feature"] = top10_display["Feature"].apply(clean_feature_label)
        top10_display[val_col] = top10_display[val_col].round(4)
        DataTable(top10_display)
        st.download_button(
            f"Download {selected} CSV",
            fi_df.to_csv(index=False).encode("utf-8"),
            "feature_importance.csv",
            "text/csv",
            width="stretch",
        )

SectionHeader(
    "Plain-Language Feature Explanations",
    "Business interpretation of the strongest churn drivers for non-technical stakeholders.",
)

with GlassCard():
    for _, row in fi_df.head(6).iterrows():
        clean_name = clean_feature_label(row["Feature"])
        interp = business_interpretation(row["Feature"], row[val_col], selected)
        st.markdown(f"- **{clean_name}** (`{row[val_col]:.4f}`): {interp}")
