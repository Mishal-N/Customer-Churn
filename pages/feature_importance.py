"""
Page 7 – Feature Importance
Model explainability with Top 10 horizontal bar charts, rankings, and business explanations.
"""

import os
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import COLORS, MODEL_COLORS
from src.feature_importance import (
    business_interpretation,
    get_dt_feature_importance,
    get_lr_coefficients,
    get_rf_feature_importance,
    save_feature_importance,
    top_n_features,
)
from src.train_models import load_model, models_exist
from src.ui_helpers import (
    load_brand_css,
    render_page_header,
    render_section_header,
    render_styled_table,
)

load_brand_css()
render_page_header(
    "Feature Importance",
    "Explore which customer attributes most strongly drive churn predictions across models.",
)

if not models_exist():
    st.warning("Please train the models first on the **Model Training** page.")
    st.stop()

with st.spinner("Loading trained models …"):
    try:
        lr_pipeline = load_model("Linear Regression")
        dt_pipeline = load_model("Decision Tree")
        rf_pipeline = load_model("Random Forest")
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()


def _clean_feature_label(name: str) -> str:
    """Shorten sklearn ColumnTransformer prefixes for cleaner chart labels."""
    return name.replace("num__", "").replace("cat__", "").replace("_", " ")


def _horizontal_bar_chart(df: pd.DataFrame, value_col: str, color: str, n: int = 10):
    top = df.head(n).copy()
    top["DisplayFeature"] = top["Feature"].apply(_clean_feature_label)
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
        height=390,
        xaxis=dict(title=value_col, gridcolor=COLORS["borders"], zerolinecolor=COLORS["borders"]),
        yaxis=dict(autorange="reversed", automargin=True, showgrid=False),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["primary_text"], family="Inter, sans-serif", size=12),
        margin=dict(l=16, r=56, t=16, b=32),
    )
    return fig


# ── Model Selector ────────────────────────────────────────────────────────────
render_section_header(
    "Model Explainability Explorer",
    "Select a model to inspect its top 10 churn-driving features and business interpretations.",
)

selected = st.selectbox(
    "Select Model",
    ["Random Forest", "Decision Tree", "Linear Regression"],
)

if selected == "Linear Regression":
    fi_df = get_lr_coefficients(lr_pipeline)
    val_col = "Coefficient"
    note = (
        "Linear Regression coefficients show the direction and magnitude of each feature's "
        "relationship with the regression churn score (not a calibrated probability)."
    )
    save_name = "linear_regression"
elif selected == "Decision Tree":
    fi_df = get_dt_feature_importance(dt_pipeline)
    val_col = "Importance"
    note = "Decision Tree importance reflects total Gini impurity reduction across tree splits."
    save_name = "decision_tree"
else:
    fi_df = get_rf_feature_importance(rf_pipeline)
    val_col = "Importance"
    note = "Random Forest importance reflects mean Gini impurity reduction averaged across all trees."
    save_name = "random_forest"

save_feature_importance(fi_df, save_name)

# ── Two-Column Chart + Rankings Table ─────────────────────────────────────────
col_chart, col_table = st.columns([3, 2])

with col_chart:
    with st.container(border=True):
        st.markdown(
            f"<div class='chart-card-title'>Top 10 Features — {selected}</div>"
            f"<div class='chart-card-sub'>{note}</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            _horizontal_bar_chart(fi_df, val_col, MODEL_COLORS[selected], n=10),
            use_container_width=True,
        )

with col_table:
    with st.container(border=True):
        st.markdown(
            "<div class='chart-card-title'>Top 10 Feature Rankings</div>"
            "<div class='chart-card-sub'>Ranked by absolute influence</div>",
            unsafe_allow_html=True,
        )
        top10_display = top_n_features(fi_df, 10, value_col=val_col).copy()
        top10_display.insert(0, "Rank", range(1, len(top10_display) + 1))
        top10_display["Feature"] = top10_display["Feature"].apply(_clean_feature_label)
        top10_display[val_col] = top10_display[val_col].round(4)
        render_styled_table(top10_display)
        st.download_button(
            f"Download {selected} CSV",
            fi_df.to_csv(index=False).encode("utf-8"),
            f"{save_name}_importance.csv",
            "text/csv",
            use_container_width=True,
        )

# ── Business Explanations ─────────────────────────────────────────────────────
render_section_header(
    "Key Feature Explanations",
    "Plain-language interpretation of the highest-ranked features in the selected model.",
)

with st.container(border=True):
    for _, row in fi_df.head(6).iterrows():
        clean_name = _clean_feature_label(row["Feature"])
        interp = business_interpretation(row["Feature"], row[val_col], selected)
        st.markdown(f"- **{clean_name}** (`{row[val_col]:.4f}`): {interp}")
