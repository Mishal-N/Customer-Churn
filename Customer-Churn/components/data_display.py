"""Data display, search, filter, skeleton, and empty state components."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from components.cards import render_html
from utilities.formatters import esc


def EmptyState(
    title: str,
    description: str,
    icon: str = "📭",
    action_label: str = "",
    action_page: str = "",
    key: str = "empty_action",
) -> None:
    """Render a clean, centered empty-state card with an optional navigation button."""
    render_html(
        f"""
        <div class='cl-empty-state'>
            <div class='cl-empty-icon'>{icon}</div>
            <div class='cl-empty-title'>{esc(title)}</div>
            <div class='cl-empty-desc'>{esc(description)}</div>
        </div>
        """
    )
    if action_label and action_page:
        pages_map = st.session_state.get("_cl_pages_map", {})
        target = pages_map.get(action_page)
        col_l, col_m, col_r = st.columns([2, 1.5, 2])
        with col_m:
            if target and st.button(action_label, key=key, width="stretch"):
                st.switch_page(target)


def LoadingSkeleton(rows: int = 3, height_px: int = 72) -> None:
    """Render shimmering placeholder blocks while data or predictions load."""
    blocks = "".join(
        f"<div class='cl-skeleton' style='height:{height_px}px; margin-bottom:12px;'></div>"
        for _ in range(rows)
    )
    render_html(f"<div>{blocks}</div>")


def DataTable(df: pd.DataFrame, max_rows: int | None = None, empty_title: str = "No matching records") -> None:
    """Render a horizontally scrollable, theme-aware HTML table."""
    if df is None or df.empty:
        EmptyState(
            title=empty_title,
            description="Adjust your filters or load data to populate this view.",
            icon="🗂️",
        )
        return

    display_df = df.head(max_rows) if max_rows else df
    headers = "".join(f"<th>{esc(col)}</th>" for col in display_df.columns)
    rows_html = []
    for _, row in display_df.iterrows():
        cells = "".join(f"<td>{esc(val)}</td>" for val in row.values)
        rows_html.append(f"<tr>{cells}</tr>")

    table_html = (
        "<div class='churnlens-table-wrap'>"
        "<table class='churnlens-table'>"
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
        "</div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def SearchBar(
    label: str = "Search",
    placeholder: str = "Search records…",
    key: str = "search_bar",
) -> str:
    """Render a consistent search input returning the stripped query string."""
    val = st.text_input(label, placeholder=placeholder, key=key)
    return val.strip() if val else ""


def FilterPanel(
    filters: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Render a responsive multi-column filter bar inside a GlassCard.

    Each filter dict accepts:
      - key: str
      - label: str
      - type: 'select' | 'search' | 'number'
      - options: list (for 'select')
      - default: Any
      - placeholder: str (for 'search')
    """
    results: dict[str, Any] = {}
    if not filters:
        return results

    with st.container(border=True):
        cols = st.columns(len(filters))
        for col, f in zip(cols, filters):
            ftype = f.get("type", "select")
            fkey = f["key"]
            flabel = f["label"]
            with col:
                if ftype == "search":
                    results[fkey] = st.text_input(
                        flabel,
                        placeholder=f.get("placeholder", ""),
                        key=f"filter_{fkey}",
                    ).strip()
                elif ftype == "number":
                    results[fkey] = st.number_input(
                        flabel,
                        value=f.get("default", 0),
                        key=f"filter_{fkey}",
                    )
                else:
                    opts = f.get("options", [])
                    idx = f.get("index", 0)
                    results[fkey] = st.selectbox(
                        flabel,
                        options=opts,
                        index=idx,
                        key=f"filter_{fkey}",
                    )
    return results
