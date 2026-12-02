"""Page layout wrapper applying theme styles, TopNavbar, and queued toast notifications."""

from __future__ import annotations

from components.feedback import render_pending_toasts
from components.top_navbar import render_top_navbar
from hooks.use_session import get_theme, init_app_state, is_sidebar_collapsed
from styles.css import inject_styles


def render_dashboard_layout(
    title: str,
    subtitle: str = "",
    breadcrumb: str = "Workspace",
) -> str:
    """
    Initialize theme/styles, render the sticky TopNavbar, and flush pending toasts.
    Returns the active theme ('light' or 'dark').
    """
    init_app_state()
    theme = get_theme()
    collapsed = is_sidebar_collapsed()
    inject_styles(theme=theme, sidebar_collapsed=collapsed)
    render_top_navbar(page_title=title, subtitle=subtitle, breadcrumb=breadcrumb)
    render_pending_toasts()
    return theme
