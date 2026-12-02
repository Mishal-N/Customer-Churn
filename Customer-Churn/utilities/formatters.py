"""Utility helpers for formatting, escaping, and label cleanup."""

from __future__ import annotations

import html
from datetime import datetime


def esc(value: object) -> str:
    """Safely HTML-escape any value for inline rendering."""
    return html.escape(str(value))


def format_currency(amount: float) -> str:
    """Format a numeric dollar value cleanly."""
    return f"${amount:,.2f}"


def format_pct(value: float, decimals: int = 1) -> str:
    """Format a percentage value."""
    return f"{value:.{decimals}f}%"


def format_number(value: int | float) -> str:
    """Format integers with thousands separator."""
    return f"{int(value):,}"


def clean_feature_label(name: str) -> str:
    """Shorten sklearn ColumnTransformer prefixes for human-readable charts and cards."""
    return (
        name.replace("num__", "")
        .replace("cat__", "")
        .replace("_", " ")
        .strip()
    )


def format_timestamp(ts: float | datetime | None) -> str:
    """Format a Unix timestamp or datetime cleanly."""
    if ts is None:
        return "—"
    dt = datetime.fromtimestamp(ts) if isinstance(ts, (int, float)) else ts
    return dt.strftime("%b %d, %Y · %H:%M")
