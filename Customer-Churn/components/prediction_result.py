"""Premium prediction result visualization, threshold display, contributing factors, and retention actions."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.cards import GlassCard, SectionHeader, StatusBadge, render_html
from styles.theme import apply_plotly_theme, get_tokens
from utilities.formatters import esc


def _build_probability_gauge(
    score_pct: float,
    risk: str,
    threshold_pct: float = 50.0,
    theme: str = "light",
) -> go.Figure:
    """Build an interactive Plotly radial gauge with threshold marker."""
    t = get_tokens(theme)
    gauge_color = (
        t["danger"]
        if risk == "High Risk"
        else (t["warning"] if risk == "Medium Risk" else t["success"])
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score_pct,
            number={"suffix": "%", "font": {"size": 34, "color": t["text_primary"]}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": t["text_secondary"]},
                "bar": {"color": gauge_color, "thickness": 0.72},
                "bgcolor": t["bg_subtle"],
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": t["success_bg"]},
                    {"range": [30, 60], "color": t["warning_bg"]},
                    {"range": [60, 100], "color": t["danger_bg"]},
                ],
                "threshold": {
                    "line": {"color": t["primary"], "width": 3},
                    "thickness": 0.85,
                    "value": threshold_pct,
                },
            },
        )
    )
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=20, b=10))
    return apply_plotly_theme(fig, theme=theme)


def _build_factors_chart(factors_df: pd.DataFrame, theme: str = "light") -> go.Figure:
    """Build a horizontal signed contribution bar chart for top contributing factors."""
    t = get_tokens(theme)
    df_plot = factors_df.copy().iloc[::-1]
    colors = [t["danger"] if v >= 0 else t["success"] for v in df_plot["Contribution"]]

    fig = go.Figure(
        go.Bar(
            x=df_plot["Contribution"],
            y=df_plot["Label"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in df_plot["Contribution"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Contribution: %{x:+.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=max(240, 34 * len(df_plot) + 40),
        margin=dict(l=12, r=56, t=12, b=24),
        xaxis_title="Impact on Churn Score (+ increases risk, − reduces risk)",
        yaxis=dict(automargin=True, showgrid=False),
    )
    return apply_plotly_theme(fig, theme=theme)


def PredictionResult(
    prediction: dict[str, Any],
    factors_df: pd.DataFrame,
    recommendations: dict[str, Any],
    customer_id: str = "Anonymous",
    theme: str = "light",
) -> None:
    """Render the complete ChurnLens prediction result glass panel."""
    t = get_tokens(theme)
    risk = prediction["risk_category"]
    churn_status = prediction["churn_status"]
    score_pct = float(prediction["churn_score_pct"])
    model_name = prediction["model_name"]
    threshold = float(prediction.get("threshold", 0.50))
    threshold_pct = round(threshold * 100, 1)

    box_class = "prediction-churn" if churn_status == "Churn" else "prediction-retained"
    risk_variant = "danger" if risk == "High Risk" else ("warning" if risk == "Medium Risk" else "success")
    status_variant = "danger" if churn_status == "Churn" else "success"
    accent_color = t["danger"] if risk == "High Risk" else (t["warning"] if risk == "Medium Risk" else t["success"])

    SectionHeader(
        "Prediction Intelligence",
        f"Real-time {model_name} evaluation for customer {customer_id}.",
    )

    render_html(
        f"""
        <div class='prediction-box {box_class}'>
            <div style='display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:18px;'>
                <div>
                    <div class='cl-stat-label'>Predicted Classification</div>
                    <div style='font-size:1.7rem; font-weight:700; color:{accent_color}; margin-top:4px;'>
                        {esc(churn_status)}
                    </div>
                    <div style='margin-top:6px;'>{StatusBadge(f"Customer: {customer_id}", variant="neutral")}</div>
                </div>
                <div>
                    <div class='cl-stat-label'>{esc(prediction["score_label"])}</div>
                    <div style='font-size:1.85rem; font-weight:700; color:var(--cl-text-primary); margin-top:4px;'>
                        {score_pct:.1f}%
                    </div>
                    <div style='margin-top:6px;'>{StatusBadge(f"Threshold: {threshold_pct:.1f}%", variant="primary")}</div>
                </div>
                <div>
                    <div class='cl-stat-label' style='margin-bottom:8px;'>Risk Tier & Model</div>
                    <div style='display:flex; gap:6px; flex-wrap:wrap;'>
                        {StatusBadge(risk, variant=risk_variant)}
                        {StatusBadge(churn_status, variant=status_variant)}
                    </div>
                    <div style='font-size:0.78rem; color:var(--cl-text-secondary); margin-top:8px;'>
                        Selected Model: <strong>{esc(model_name)}</strong>
                    </div>
                </div>
            </div>
        </div>
        """
    )

    if model_name == "Linear Regression":
        render_html(
            """
            <div class='info-box'>
                <strong>Calibration Notice:</strong> Linear Regression outputs a regression-based
                churn score clipped to [0, 1], not a calibrated probability. Select a classification
                model (e.g. Random Forest, LightGBM, Logistic Regression) for probabilistic estimates.
            </div>
            """
        )

    col_gauge, col_factors = st.columns([1, 1.45])
    with col_gauge:
        with GlassCard(
            title="Churn Probability Gauge",
            subtitle=f"Decision line at optimized threshold ({threshold_pct:.1f}%)",
            variant="frosted",
        ):
            st.plotly_chart(
                _build_probability_gauge(score_pct, risk, threshold_pct=threshold_pct, theme=theme),
                width="stretch",
                config={"displayModeBar": False},
            )

    with col_factors:
        with GlassCard(
            title="Main Contributing Features",
            subtitle=f"Customer-specific drivers computed from {model_name}",
            variant="frosted",
        ):
            if factors_df is not None and not factors_df.empty:
                st.plotly_chart(
                    _build_factors_chart(factors_df, theme=theme),
                    width="stretch",
                    config={"displayModeBar": False},
                )
            else:
                st.caption("No individual factor contributions available for this profile.")

    with GlassCard(
        title="Personalized Retention Actions",
        subtitle=f"Tailored strategy for {risk} ({churn_status}) profile",
        accent_color=accent_color,
        variant="gradient",
    ):
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            st.markdown("**Core Retention Playbook**")
            for rec in recommendations["primary_recommendations"]:
                st.markdown(f"- {rec}")
        with r_col2:
            st.markdown("**Profile-Specific Triggers**")
            if recommendations["conditional_recommendations"]:
                for rec in recommendations["conditional_recommendations"]:
                    st.markdown(f"- {rec}")
            else:
                st.caption("No additional attribute-specific triggers detected for this profile.")
        st.caption(recommendations["disclaimer"])
