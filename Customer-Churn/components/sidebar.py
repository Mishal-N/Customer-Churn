"""Modular collapsible ChurnLens sidebar navigation component."""

from __future__ import annotations

from typing import Any

import streamlit as st

from components.cards import render_html
from hooks.use_session import is_sidebar_collapsed, toggle_sidebar
from src.data_loader import dataset_exists
from src.train_models import models_exist


def render_sidebar(
    pages: list[Any],
    nav_items: list[tuple[str, str, str]],
    current_page: Any,
) -> None:
    """Render the collapsible Deep Burgundy -> Dark Wine navigation sidebar."""
    collapsed = is_sidebar_collapsed()

    with st.sidebar:
        render_html(
            """
            <div class='sidebar-brand'>
                <div class='sidebar-brand-row'>
                    <span class='sidebar-logo-mark'>
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none"
                             stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M3 3v18h18"/>
                            <path d="M18 17V9"/>
                            <path d="M13 17V5"/>
                            <path d="M8 17v-3"/>
                        </svg>
                    </span>
                    <div class='sidebar-brand-text'>
                        <div class='sidebar-brand-title'>ChurnLens</div>
                        <div class='sidebar-brand-sub'>Retention Intelligence</div>
                    </div>
                </div>
            </div>
            """
        )

        collapse_label = "Expand" if collapsed else "Collapse Sidebar"
        if st.button(collapse_label, key="sidebar_collapse_btn", type="secondary", width="stretch"):
            toggle_sidebar()
            st.rerun()

        render_html("<div class='sidebar-nav-label'>Workspace</div>")

        for page_obj, (label, _path, btn_key) in zip(pages, nav_items):
            is_active = current_page == page_obj
            btn_type = "primary" if is_active else "secondary"
            if st.button(
                label,
                key=btn_key,
                type=btn_type,
                width="stretch",
            ):
                st.switch_page(page_obj)

        ds_status = "Dataset Ready" if dataset_exists() else "No Dataset"
        ml_status = "3 Models Active" if models_exist() else "Models Untrained"
        render_html(
            f"""
            <div class='sidebar-footer-card'>
                <div style='font-weight:700; margin-bottom:4px;'>System Health</div>
                <div style='opacity:0.86;'>● {ds_status}</div>
                <div style='opacity:0.86;'>● {ml_status}</div>
            </div>
            """
        )
