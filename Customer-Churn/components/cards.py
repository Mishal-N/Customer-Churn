"""Core card, badge, metric, glass container, and section header components for ChurnLens."""

from __future__ import annotations

from contextlib import contextmanager
import textwrap
from typing import Iterator

import streamlit as st

from styles.theme import apply_plotly_theme
from utilities.formatters import esc


def render_html(raw_html: str) -> None:
    """Safely render dedented HTML in Streamlit without Markdown code-block parsing."""
    lines = [line.strip() for line in textwrap.dedent(raw_html).splitlines() if line.strip()]
    st.markdown(" ".join(lines), unsafe_allow_html=True)


def StatusBadge(label: str, variant: str = "neutral", dot: bool = True) -> str:
    """Return HTML markup for a semantic status pill (success | warning | danger | info | primary | neutral)."""
    safe = esc(label)
    dot_html = "<span class='cl-badge-dot' style='background:currentColor;'></span>" if dot else ""
    return f"<span class='cl-badge cl-badge-{variant}'>{dot_html}{safe}</span>"


def SectionHeader(title: str, subtitle: str = "") -> None:
    """Render a clean, bordered section header with optional subtitle."""
    sub_html = f"<div class='section-subtitle'>{esc(subtitle)}</div>" if subtitle else ""
    render_html(
        f"""
        <div class='section-block-header'>
            <div class='section-title-text'>{esc(title)}</div>
            {sub_html}
        </div>
        """
    )


def MetricCard(
    label: str,
    value: str,
    delta: str = "",
    delta_variant: str = "neutral",
    icon: str = "📊",
    accent_color: str = "#861629",
    helper: str = "",
    delay_ms: int = 0,
) -> None:
    """Render an elevated Highlighted Metric Glass card with smooth entrance and delta badge."""
    badge_html = StatusBadge(delta, variant=delta_variant, dot=False) if delta else ""
    helper_html = f"<span>{esc(helper)}</span>" if helper else "<span></span>"
    render_html(
        f"""
        <div class='cl-stat-card' style='animation-delay:{delay_ms}ms; border-top: 3px solid {accent_color};'>
            <div class='cl-stat-top'>
                <span class='cl-stat-label'>{esc(label)}</span>
                <span class='cl-stat-icon' style='background:{accent_color}1A; color:{accent_color};'>{icon}</span>
            </div>
            <div class='cl-stat-value'>{esc(value)}</div>
            <div class='cl-stat-footer'>
                {helper_html}
                {badge_html}
            </div>
        </div>
        """
    )


# Backward/component alias
StatCard = MetricCard


@contextmanager
def GlassCard(
    title: str = "",
    subtitle: str = "",
    accent_color: str | None = None,
    variant: str = "standard",
) -> Iterator[None]:
    """
    Context manager wrapping a glassmorphic container.
    Variants: 'standard' | 'gradient' | 'frosted' | 'interactive' | 'metric' | 'result'.
    """
    with st.container(border=True):
        if title or variant != "standard":
            accent_bar = (
                f"border-left: 3px solid {accent_color}; padding-left: 10px;"
                if accent_color
                else ""
            )
            sub_html = f"<div class='chart-card-sub'>{esc(subtitle)}</div>" if subtitle else ""
            if title:
                render_html(
                    f"""
                    <div class='cl-glass-{variant}' style='{accent_bar} margin-bottom: 6px; border-radius: 10px; padding: 2px 4px;'>
                        <div class='chart-card-title'>{esc(title)}</div>
                        {sub_html}
                    </div>
                    """
                )
        yield


def ChartCard(
    fig,
    title: str,
    subtitle: str = "",
    caption: str = "",
    theme: str = "light",
    height: int | None = None,
) -> None:
    """Render a Plotly figure inside a themed GlassCard with responsive sizing."""
    themed_fig = apply_plotly_theme(fig, theme=theme, title="", height=height)
    with GlassCard(title=title, subtitle=subtitle, variant="frosted"):
        st.plotly_chart(themed_fig, width="stretch", config={"displayModeBar": "hover"})
        if caption:
            st.caption(caption)
