"""Design system tokens and Plotly theme helpers for ChurnLens."""

from __future__ import annotations

from typing import Any

THEME_TOKENS: dict[str, dict[str, str]] = {
    "light": {
        "name": "light",
        "primary": "#861629",
        "primary_dark": "#5D1020",
        "wine_red": "#751329",
        "rose_accent": "#C75C72",
        "primary_soft": "#F7EDEF",
        "accent_glow": "rgba(134, 22, 41, 0.18)",
        "bg_main": "#FCF8F6",
        "bg_surface": "#FFFFFF",
        "bg_elevated": "#FFFFFF",
        "bg_glass": "rgba(255, 255, 255, 0.60)",
        "bg_glass_solid": "#FFFFFF",
        "bg_nav_glass": "rgba(252, 248, 246, 0.78)",
        "bg_subtle": "#F7EDEF",
        "text_primary": "#29212A",
        "text_secondary": "#81747A",
        "border": "rgba(255, 255, 255, 0.75)",
        "border_subtle": "rgba(134, 22, 41, 0.12)",
        "border_strong": "rgba(134, 22, 41, 0.24)",
        "shadow_sm": "0 4px 16px rgba(75, 20, 35, 0.05)",
        "shadow_md": "0 8px 32px rgba(75, 20, 35, 0.08)",
        "shadow_glow": "0 8px 24px rgba(134, 22, 41, 0.24)",
        "success": "#059669",
        "success_bg": "rgba(16, 185, 129, 0.12)",
        "warning": "#D97706",
        "warning_bg": "rgba(245, 158, 11, 0.13)",
        "danger": "#E11D48",
        "danger_bg": "rgba(225, 29, 72, 0.11)",
        "info": "#2563EB",
        "info_bg": "rgba(59, 130, 246, 0.11)",
        "grid_color": "rgba(129, 116, 122, 0.15)",
        "chart_retained": "#059669",
        "chart_churned": "#861629",
        "chart_secondary": "#C75C72",
        "chart_tertiary": "#2563EB",
    },
    "dark": {
        "name": "dark",
        "primary": "#C75C72",
        "primary_dark": "#5D1020",
        "wine_red": "#751329",
        "rose_accent": "#C75C72",
        "primary_soft": "rgba(134, 22, 41, 0.25)",
        "accent_glow": "rgba(199, 92, 114, 0.32)",
        "bg_main": "#120E13",
        "bg_surface": "#1B151D",
        "bg_elevated": "#241C27",
        "bg_glass": "rgba(29, 21, 31, 0.72)",
        "bg_glass_solid": "#1B151D",
        "bg_nav_glass": "rgba(18, 14, 19, 0.78)",
        "bg_subtle": "rgba(247, 237, 239, 0.06)",
        "text_primary": "#F8F3F5",
        "text_secondary": "#B2A4AB",
        "border": "rgba(247, 237, 239, 0.14)",
        "border_subtle": "rgba(247, 237, 239, 0.10)",
        "border_strong": "rgba(199, 92, 114, 0.35)",
        "shadow_sm": "0 4px 16px rgba(0, 0, 0, 0.30)",
        "shadow_md": "0 12px 36px rgba(0, 0, 0, 0.45)",
        "shadow_glow": "0 8px 26px rgba(199, 92, 114, 0.28)",
        "success": "#34D399",
        "success_bg": "rgba(16, 185, 129, 0.16)",
        "warning": "#FBBF24",
        "warning_bg": "rgba(245, 158, 11, 0.16)",
        "danger": "#FB7185",
        "danger_bg": "rgba(225, 29, 72, 0.18)",
        "info": "#60A5FA",
        "info_bg": "rgba(59, 130, 246, 0.16)",
        "grid_color": "rgba(247, 237, 239, 0.09)",
        "chart_retained": "#34D399",
        "chart_churned": "#FB7185",
        "chart_secondary": "#C75C72",
        "chart_tertiary": "#60A5FA",
    },
}


def get_tokens(theme: str = "light") -> dict[str, str]:
    """Return design token dictionary for 'light' or 'dark'."""
    return THEME_TOKENS.get(theme, THEME_TOKENS["light"])


def apply_plotly_theme(
    fig: Any,
    theme: str = "light",
    title: str | None = None,
    height: int | None = None,
) -> Any:
    """Apply consistent ChurnLens light/dark theme styling and smooth transitions to any Plotly figure."""
    t = get_tokens(theme)
    layout_updates: dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"color": t["text_primary"], "family": "Inter, 'Segoe UI', sans-serif", "size": 12},
        "hoverlabel": {
            "bgcolor": t["bg_elevated"],
            "bordercolor": t["border_strong"],
            "font": {"color": t["text_primary"], "family": "Inter, sans-serif", "size": 12},
        },
        "transition": {"duration": 350, "easing": "cubic-in-out"},
    }
    if title is not None:
        layout_updates["title"] = {"text": title, "font": {"size": 14, "color": t["text_primary"]}} if title else None
    if height is not None:
        layout_updates["height"] = height

    fig.update_layout(**layout_updates)
    fig.update_xaxes(
        gridcolor=t["grid_color"],
        zerolinecolor=t["grid_color"],
        tickfont={"color": t["text_secondary"]},
        title_font={"color": t["text_secondary"]},
    )
    fig.update_yaxes(
        gridcolor=t["grid_color"],
        zerolinecolor=t["grid_color"],
        tickfont={"color": t["text_secondary"]},
        title_font={"color": t["text_secondary"]},
    )
    if fig.layout.legend:
        fig.update_layout(
            legend={
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "font": {"color": t["text_secondary"], "size": 11},
            }
        )
    return fig
