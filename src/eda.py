"""
EDA chart generation using Plotly.
All charts use actual dataset values.
"""

import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import COLORS, MODEL_COLORS, TARGET_COLUMN

C = COLORS
CHURNED_COLOR = MODEL_COLORS["Churned"]
RETAINED_COLOR = MODEL_COLORS["Retained"]


def _churn_palette():
    return [RETAINED_COLOR, CHURNED_COLOR]


def _apply_layout(fig, title: str = "", height: int = 360):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=C["primary_text"])) if title else None,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=C["primary_text"], family="Inter, sans-serif", size=12),
        margin=dict(l=36, r=24, t=44 if title else 24, b=36),
        legend=dict(
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor=C["borders"],
            borderwidth=1,
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        xaxis=dict(
            gridcolor=C["borders"],
            zerolinecolor=C["borders"],
            showgrid=False,
        ),
        yaxis=dict(
            gridcolor=C["borders"],
            zerolinecolor=C["borders"],
            gridwidth=0.6,
        ),
    )
    return fig


# ─── Demographics ─────────────────────────────────────────────────────────────

def plot_gender_distribution(df: pd.DataFrame):
    counts = df["gender"].value_counts().reset_index()
    counts.columns = ["Gender", "Count"]
    fig = px.pie(counts, names="Gender", values="Count",
                 color_discrete_sequence=[C["primary_burgundy"], C["warm_peach"]])
    return _apply_layout(fig, "Gender Distribution")


def plot_senior_citizen(df: pd.DataFrame):
    counts = df["SeniorCitizen"].map({"1": "Senior", "0": "Non-Senior", 1: "Senior", 0: "Non-Senior"}).value_counts().reset_index()
    counts.columns = ["Category", "Count"]
    fig = px.bar(counts, x="Category", y="Count",
                 color="Category",
                 color_discrete_sequence=[C["primary_burgundy"], C["warm_peach"]])
    return _apply_layout(fig, "Senior Citizen Distribution")


def plot_partner_dependents(df: pd.DataFrame):
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Partner", "Dependents"])
    for col, pos in [("Partner", 1), ("Dependents", 2)]:
        counts = df[col].value_counts()
        fig.add_trace(go.Bar(
            x=counts.index.tolist(), y=counts.values.tolist(),
            marker_color=[C["primary_burgundy"], C["warm_peach"]],
            name=col,
        ), row=1, col=pos)
    return _apply_layout(fig, "Partner & Dependents Distribution", height=350)


# ─── Churn distribution ───────────────────────────────────────────────────────

def plot_churn_distribution(df: pd.DataFrame):
    counts = df[TARGET_COLUMN].value_counts().reset_index()
    counts.columns = ["Churn", "Count"]
    counts["Pct"] = (counts["Count"] / counts["Count"].sum() * 100).round(1)
    fig = px.bar(counts, x="Churn", y="Count", text="Pct",
                 color="Churn",
                 color_discrete_map={"Yes": CHURNED_COLOR, "No": RETAINED_COLOR})
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    return _apply_layout(fig, "Churn vs Retained")


def plot_churn_by_contract(df: pd.DataFrame):
    grouped = df.groupby(["Contract", TARGET_COLUMN]).size().reset_index(name="Count")
    fig = px.bar(grouped, x="Contract", y="Count", color=TARGET_COLUMN,
                 barmode="group",
                 color_discrete_map={"Yes": CHURNED_COLOR, "No": RETAINED_COLOR})
    return _apply_layout(fig, "Churn Rate by Contract Type")


def plot_churn_by_payment(df: pd.DataFrame):
    grouped = df.groupby(["PaymentMethod", TARGET_COLUMN]).size().reset_index(name="Count")
    fig = px.bar(grouped, x="PaymentMethod", y="Count", color=TARGET_COLUMN,
                 barmode="group",
                 color_discrete_map={"Yes": CHURNED_COLOR, "No": RETAINED_COLOR})
    fig.update_xaxes(tickangle=-20)
    return _apply_layout(fig, "Churn by Payment Method", height=450)


def plot_churn_by_internet(df: pd.DataFrame):
    grouped = df.groupby(["InternetService", TARGET_COLUMN]).size().reset_index(name="Count")
    fig = px.bar(grouped, x="InternetService", y="Count", color=TARGET_COLUMN,
                 barmode="group",
                 color_discrete_map={"Yes": CHURNED_COLOR, "No": RETAINED_COLOR})
    return _apply_layout(fig, "Churn by Internet Service")


def plot_churn_by_gender(df: pd.DataFrame):
    rate = df.groupby("gender")[TARGET_COLUMN].apply(
        lambda s: (s == "Yes").mean() * 100
    ).reset_index()
    rate.columns = ["Gender", "Churn Rate (%)"]
    fig = px.bar(rate, x="Gender", y="Churn Rate (%)",
                 color="Gender",
                 color_discrete_sequence=[C["primary_burgundy"], C["warm_peach"]])
    return _apply_layout(fig, "Churn Rate by Gender")


# ─── Billing & Tenure ─────────────────────────────────────────────────────────

def plot_tenure_distribution(df: pd.DataFrame):
    fig = px.histogram(df, x="tenure", color=TARGET_COLUMN, nbins=50,
                       color_discrete_map={"Yes": CHURNED_COLOR, "No": RETAINED_COLOR},
                       barmode="overlay", opacity=0.7)
    return _apply_layout(fig, "Tenure Distribution by Churn")


def plot_monthly_charges(df: pd.DataFrame):
    fig = px.histogram(df, x="MonthlyCharges", color=TARGET_COLUMN, nbins=50,
                       color_discrete_map={"Yes": CHURNED_COLOR, "No": RETAINED_COLOR},
                       barmode="overlay", opacity=0.7)
    return _apply_layout(fig, "Monthly Charges Distribution by Churn")


def plot_total_charges(df: pd.DataFrame):
    fig = px.histogram(df, x="TotalCharges", color=TARGET_COLUMN, nbins=50,
                       color_discrete_map={"Yes": CHURNED_COLOR, "No": RETAINED_COLOR},
                       barmode="overlay", opacity=0.7)
    return _apply_layout(fig, "Total Charges Distribution by Churn")


def plot_tenure_vs_monthly(df: pd.DataFrame):
    fig = px.scatter(df, x="tenure", y="MonthlyCharges",
                     color=TARGET_COLUMN,
                     color_discrete_map={"Yes": CHURNED_COLOR, "No": RETAINED_COLOR},
                     opacity=0.5)
    return _apply_layout(fig, "Tenure vs Monthly Charges")


# ─── Subscription ─────────────────────────────────────────────────────────────

def plot_contract_distribution(df: pd.DataFrame):
    counts = df["Contract"].value_counts().reset_index()
    counts.columns = ["Contract", "Count"]
    fig = px.pie(counts, names="Contract", values="Count",
                 color_discrete_sequence=[C["primary_burgundy"], C["secondary_terracotta"], C["warm_peach"]])
    return _apply_layout(fig, "Contract Type Distribution")


def plot_payment_distribution(df: pd.DataFrame):
    counts = df["PaymentMethod"].value_counts().reset_index()
    counts.columns = ["Method", "Count"]
    fig = px.bar(counts, x="Method", y="Count",
                 color="Method",
                 color_discrete_sequence=[
                     C["primary_burgundy"], C["secondary_terracotta"],
                     C["warm_peach"], C["soft_pink"]
                 ])
    fig.update_xaxes(tickangle=-20)
    return _apply_layout(fig, "Payment Method Distribution", height=430)


# ─── Correlation ──────────────────────────────────────────────────────────────

def plot_correlation_heatmap(df: pd.DataFrame):
    num_df = df.select_dtypes(include=[np.number])
    if "SeniorCitizen" in num_df.columns:
        pass  # already numeric
    # Add encoded churn
    num_df = num_df.copy()
    num_df["Churn_encoded"] = (df[TARGET_COLUMN] == "Yes").astype(int)
    corr = num_df.corr()

    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.columns.tolist(),
            colorscale=[
                [0, C["warm_peach"]],
                [0.5, "#FFFFFF"],
                [1, C["primary_burgundy"]],
            ],
            zmin=-1, zmax=1,
            text=corr.round(2).values,
            texttemplate="%{text}",
        )
    )
    return _apply_layout(fig, "Numerical Feature Correlation Heatmap", height=450)


# ─── Churn rate by tenure bins ────────────────────────────────────────────────

def plot_churn_by_tenure_bins(df: pd.DataFrame):
    df2 = df.copy()
    df2["Tenure Group"] = pd.cut(
        df2["tenure"],
        bins=[0, 12, 24, 36, 48, 60, 100],
        labels=["0-12", "13-24", "25-36", "37-48", "49-60", "61+"],
    )
    rate = df2.groupby("Tenure Group", observed=True)[TARGET_COLUMN].apply(
        lambda s: (s == "Yes").mean() * 100
    ).reset_index()
    rate.columns = ["Tenure Group", "Churn Rate (%)"]
    fig = px.bar(rate, x="Tenure Group", y="Churn Rate (%)",
                 color="Churn Rate (%)",
                 color_continuous_scale=[C["warm_peach"], C["primary_burgundy"]])
    return _apply_layout(fig, "Churn Rate by Tenure Group")
