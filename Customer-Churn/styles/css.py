"""Dynamic CSS injection for Light/Dark themes and collapsible sidebar."""

from __future__ import annotations

import os
import streamlit as st

from config import ASSETS_DIR
from styles.theme import get_tokens


def inject_styles(theme: str = "light", sidebar_collapsed: bool = False) -> None:
    """Inject base stylesheet plus dynamic theme variables and sidebar layout rules."""
    t = get_tokens(theme)
    css_path = os.path.join(ASSETS_DIR, "styles.css")
    base_css = ""
    if os.path.exists(css_path):
        with open(css_path, encoding="utf-8") as f:
            base_css = f.read()

    if theme == "dark":
        ambient_bg = (
            "radial-gradient(900px 420px at 88% -8%, rgba(184, 41, 66, 0.16), transparent 65%), "
            "radial-gradient(700px 380px at 12% 105%, rgba(101, 16, 32, 0.18), transparent 60%), "
            f"{t['bg_main']}"
        )
        color_scheme = "dark"
    else:
        ambient_bg = (
            "radial-gradient(920px 420px at 88% -8%, rgba(247, 237, 239, 0.95), transparent 65%), "
            "radial-gradient(720px 360px at 10% 100%, rgba(247, 237, 239, 0.65), transparent 60%), "
            f"{t['bg_main']}"
        )
        color_scheme = "light"

    sidebar_css = ""
    if sidebar_collapsed:
        sidebar_css = """
        @media (min-width: 769px) {
            [data-testid="stSidebar"] {
                min-width: 78px !important;
                max-width: 78px !important;
                width: 78px !important;
            }
            [data-testid="stSidebar"] .sidebar-brand-text,
            [data-testid="stSidebar"] .sidebar-nav-label,
            [data-testid="stSidebar"] .sidebar-footer-card {
                display: none !important;
            }
            [data-testid="stSidebar"] .sidebar-brand {
                padding: 4px 0 12px 0 !important;
                display: flex;
                justify-content: center;
            }
            [data-testid="stSidebar"] .sidebar-brand-row {
                justify-content: center !important;
            }
            [data-testid="stSidebar"] .stButton > button {
                justify-content: center !important;
                padding: 0 !important;
                gap: 0 !important;
                font-size: 0 !important;
            }
            [data-testid="stSidebar"] .stButton > button p,
            [data-testid="stSidebar"] .stButton > button span {
                display: none !important;
            }
            [data-testid="stSidebar"] .stButton > button::before {
                margin: 0 !important;
                width: 18px !important;
                height: 18px !important;
            }
            [data-testid="stSidebar"] .st-key-sidebar_collapse_btn button::before {
                width: 17px !important;
                height: 17px !important;
            }
            /* Tooltip on hover in collapsed mode */
            [data-testid="stSidebar"] .stButton {
                position: relative;
            }
            [data-testid="stSidebar"] .stButton > button:hover::after {
                position: fixed;
                left: 84px;
                z-index: 9999;
                background: #29212A;
                color: #FFFFFF;
                font-size: 0.76rem;
                font-weight: 600;
                padding: 5px 10px;
                border-radius: 8px;
                white-space: nowrap;
                box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
                pointer-events: none;
            }
            .st-key-sidebar_collapse_btn button:hover::after { content: "Expand Sidebar"; }
            .st-key-nav_home button:hover::after { content: "Home Dashboard"; }
            .st-key-nav_dataset button:hover::after { content: "Dataset Explorer"; }
            .st-key-nav_prep button:hover::after { content: "Preprocessing"; }
            .st-key-nav_eda button:hover::after { content: "Exploratory Analysis"; }
            .st-key-nav_train button:hover::after { content: "Model Training"; }
            .st-key-nav_compare button:hover::after { content: "Model Comparison"; }
            .st-key-nav_fi button:hover::after { content: "Feature Importance"; }
            .st-key-nav_predict button:hover::after { content: "Churn Prediction"; }
            .st-key-nav_retention button:hover::after { content: "Retention Actions"; }
            .st-key-nav_history button:hover::after { content: "Prediction History"; }
            .st-key-nav_about button:hover::after { content: "About Project"; }
        }
        """

    dynamic_vars = f"""
    :root,
    [data-theme="dark"],
    [data-theme="light"] {{
        color-scheme: {color_scheme} !important;
        --cl-primary: {t['primary']};
        --cl-primary-dark: {t['primary_dark']};
        --cl-wine-red: {t['wine_red']};
        --cl-rose-accent: {t['rose_accent']};
        --cl-primary-soft: {t['primary_soft']};
        --cl-accent-glow: {t['accent_glow']};
        --cl-bg-main: {t['bg_main']};
        --cl-bg-ambient: {ambient_bg};
        --cl-bg-surface: {t['bg_surface']};
        --cl-bg-elevated: {t['bg_elevated']};
        --cl-bg-glass: {t['bg_glass']};
        --cl-bg-glass-solid: {t['bg_glass_solid']};
        --cl-bg-nav-glass: {t['bg_nav_glass']};
        --cl-bg-subtle: {t['bg_subtle']};
        --cl-text-primary: {t['text_primary']};
        --cl-text-secondary: {t['text_secondary']};
        --cl-border: {t['border']};
        --cl-border-subtle: {t['border_subtle']};
        --cl-border-strong: {t['border_strong']};
        --cl-shadow-sm: {t['shadow_sm']};
        --cl-shadow-md: {t['shadow_md']};
        --cl-shadow-glow: {t['shadow_glow']};
        --cl-success: {t['success']};
        --cl-success-bg: {t['success_bg']};
        --cl-warning: {t['warning']};
        --cl-warning-bg: {t['warning_bg']};
        --cl-danger: {t['danger']};
        --cl-danger-bg: {t['danger_bg']};
        --cl-info: {t['info']};
        --cl-info-bg: {t['info_bg']};
        --primary-color: {t['primary']} !important;
        --background-color: {t['bg_main']} !important;
        --secondary-background-color: {t['bg_surface']} !important;
        --text-color: {t['text_primary']} !important;
    }}
    {sidebar_css}
    """

    st.markdown(f"<style>{base_css}\n{dynamic_vars}</style>", unsafe_allow_html=True)
