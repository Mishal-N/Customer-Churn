"""
Shared UI helpers for consistent ChurnLens SaaS styling across all pages.
All HTML passed to st.markdown() is dedented/minified to avoid Markdown indented code blocks.
"""

from datetime import datetime
import html
import os
import textwrap

import pandas as pd
import streamlit as st

from config import ASSETS_DIR, METADATA_PATH, RAW_DATA_PATH


def load_brand_css():
    """Inject the ChurnLens brand CSS stylesheet."""
    css_path = os.path.join(ASSETS_DIR, "styles.css")
    if os.path.exists(css_path):
        with open(css_path, encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def render_html(raw_html: str):
    """Safely render HTML in Streamlit without Markdown 4-space code-block parsing."""
    lines = [line.strip() for line in textwrap.dedent(raw_html).splitlines() if line.strip()]
    st.markdown(" ".join(lines), unsafe_allow_html=True)


def _get_dataset_status() -> tuple[bool, str, str]:
    """Return (is_loaded, status_label, last_updated_str)."""
    if os.path.exists(RAW_DATA_PATH):
        mtime = datetime.fromtimestamp(os.path.getmtime(RAW_DATA_PATH))
        ts = mtime.strftime("%b %d, %Y %H:%M")
        row_info = ""
        if "df" in st.session_state and isinstance(st.session_state["df"], pd.DataFrame):
            row_info = f" · {len(st.session_state['df']):,} rows"
        return True, f"Dataset Ready{row_info}", f"Updated {ts}"
    return False, "No Dataset Loaded", "Upload CSV in Dataset Explorer"


def _get_model_status() -> str:
    """Return last model training timestamp if available."""
    if os.path.exists(METADATA_PATH):
        mtime = datetime.fromtimestamp(os.path.getmtime(METADATA_PATH))
        return f"Models trained {mtime.strftime('%b %d, %Y %H:%M')}"
    return "Models not trained"


def render_page_header(title: str, subtitle: str = "", show_status: bool = True):
    """Render a consistent SaaS header with serif title, subtitle, and status pills."""
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)

    status_html = ""
    if show_status:
        loaded, ds_label, ds_time = _get_dataset_status()
        model_time = _get_model_status()
        dot_color = "#E29B6A" if loaded else "#CE4F2F"
        status_html = (
            "<div class='header-meta'>"
            f"<span class='status-pill'>"
            f"<span class='status-dot' style='background:{dot_color};'></span>"
            f"{html.escape(ds_label)}</span>"
            f"<span class='status-pill status-pill-muted'>{html.escape(ds_time)}</span>"
            f"<span class='status-pill status-pill-muted'>{html.escape(model_time)}</span>"
            "</div>"
        )

    sub_html = f"<p class='churnlens-subtitle'>{safe_sub}</p>" if subtitle else ""

    render_html(
        f"""
        <div class='churnlens-page-header'>
            <div class='churnlens-header-top'>
                <div>
                    <h1 class='churnlens-page-title'>{safe_title}</h1>
                    {sub_html}
                </div>
                {status_html}
            </div>
        </div>
        """
    )


def render_section_header(title: str, subtitle: str = ""):
    """Render a clean, minimal section header with optional description."""
    safe_title = html.escape(title)
    sub_html = (
        f"<div class='section-subtitle'>{html.escape(subtitle)}</div>"
        if subtitle
        else ""
    )
    render_html(
        f"<div class='section-block-header'>"
        f"<div class='section-title-text'>{safe_title}</div>"
        f"{sub_html}</div>"
    )


def render_styled_table(df: pd.DataFrame, max_rows: int | None = None):
    """
    Render a DataFrame as a clean light-themed HTML table with:
    - White background
    - Burgundy header accents (#8E1523)
    - Dark readable text (#351417)
    - Light pink borders (#F0D9D5)
    - Alternating subtle row backgrounds (#FFF9F7)
    """
    if df is None or df.empty:
        st.info("No records to display.")
        return

    display_df = df.head(max_rows) if max_rows else df

    headers = "".join(
        f"<th>{html.escape(str(col))}</th>" for col in display_df.columns
    )
    rows_html = []
    for _, row in display_df.iterrows():
        cells = "".join(
            f"<td>{html.escape(str(val))}</td>" for val in row.values
        )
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
