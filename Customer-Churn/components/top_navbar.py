"""Sticky glassmorphic TopNavbar with breadcrumbs, search, notifications, theme toggle, deployment & profile."""

from __future__ import annotations

import os
import streamlit as st

from components.cards import GlassCard, StatusBadge, render_html
from components.data_display import DataTable
from config import EVAL_REPORT_PDF
from hooks.use_session import (
    get_cached_dataset,
    get_cached_predictions,
    get_notifications,
    get_theme,
    push_toast,
    toggle_theme,
)
from services.analytics_service import get_system_timestamps, search_workspace
from src.data_loader import dataset_exists
from src.report_generator import generate_pdf_report
from src.train_models import models_exist
from utilities.formatters import esc


def render_top_navbar(
    page_title: str,
    subtitle: str = "",
    breadcrumb: str = "Workspace",
) -> None:
    """Render the sticky translucent top navigation bar and interactive global search."""
    theme = get_theme()
    ds_loaded = dataset_exists()
    df = get_cached_dataset() if ds_loaded else None
    hist_df = get_cached_predictions()
    timestamps = get_system_timestamps()
    notifications = get_notifications()
    pages_map = st.session_state.get("_cl_pages_map", {})
    nav_items = st.session_state.get("_cl_nav_items", [])

    ds_badge = (
        StatusBadge(
            f"Dataset Ready · {len(df):,} rows" if df is not None else "Dataset Ready",
            variant="success",
        )
        if ds_loaded
        else StatusBadge("No Dataset", variant="warning")
    )

    sub_html = f"<div class='cl-topbar-sub'>{esc(subtitle)}</div>" if subtitle else ""

    with st.container():
        render_html(
            f"""
            <div class='cl-topbar-shell'>
                <div style='display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px;'>
                    <div>
                        <div class='cl-breadcrumb'>
                            <span>ChurnLens</span>
                            <span class='cl-breadcrumb-sep'>›</span>
                            <span>{esc(breadcrumb)}</span>
                            <span class='cl-breadcrumb-sep'>›</span>
                            <span class='cl-breadcrumb-active'>{esc(page_title)}</span>
                        </div>
                        <h1 class='cl-topbar-title'>{esc(page_title)}</h1>
                        {sub_html}
                    </div>
                    <div style='display:flex; flex-wrap:wrap; align-items:center; gap:8px;'>
                        {ds_badge}
                        <span class='cl-badge cl-badge-neutral'>Updated {esc(timestamps['dataset_updated'])}</span>
                        <span class='cl-badge cl-badge-primary'>ML: {esc(timestamps['models_trained'])}</span>
                    </div>
                </div>
            </div>
            """
        )

        # Interactive control strip integrated cleanly under the glass navbar
        c_search, c_notif, c_theme, c_deploy, c_profile = st.columns([3.8, 1.15, 0.95, 1.25, 1.2])

        with c_search:
            search_q = st.text_input(
                "Global Search",
                placeholder="Search pages, customer ID (e.g. CUST-1042), or risk tier…",
                label_visibility="collapsed",
                key="global_search_input",
            )

        with c_notif:
            badge_cnt = len(notifications)
            with st.popover(f"🔔 Alerts ({badge_cnt})", width="stretch"):
                st.markdown("**System Notifications**")
                for note in notifications:
                    lvl = note["level"]
                    if lvl == "danger":
                        st.error(f"**{note['title']}** — {note['detail']}")
                    elif lvl == "warning":
                        st.warning(f"**{note['title']}** — {note['detail']}")
                    elif lvl == "success":
                        st.success(f"**{note['title']}** — {note['detail']}")
                    else:
                        st.info(f"**{note['title']}** — {note['detail']}")

        with c_theme:
            theme_label = "🌙 Dark" if theme == "light" else "☀️ Light"
            if st.button(theme_label, key="navbar_theme_toggle", type="secondary", width="stretch"):
                new_t = toggle_theme()
                push_toast(f"Switched to {new_t.title()} Mode", icon="🎨")
                st.rerun()

        with c_deploy:
            with st.popover("🚀 Deploy / Export", width="stretch"):
                st.markdown("**Workspace Actions**")
                st.caption(f"Server: `localhost:8501` · Models: {'Ready' if models_exist() else 'Not Trained'}")
                if st.button("Generate PDF Report", key="nav_gen_pdf", type="primary", width="stretch"):
                    try:
                        pdf_path = generate_pdf_report()
                        st.session_state["nav_pdf_path"] = pdf_path
                        push_toast("Evaluation PDF generated!", icon="📄")
                    except Exception as exc:
                        st.error(f"PDF export failed: {exc}")

                pdf_path = st.session_state.get("nav_pdf_path") or (
                    EVAL_REPORT_PDF if os.path.exists(EVAL_REPORT_PDF) else None
                )
                if pdf_path and os.path.exists(pdf_path):
                    with open(pdf_path, "rb") as f:
                        st.download_button(
                            "Download PDF Report",
                            data=f.read(),
                            file_name="model_evaluation_report.pdf",
                            mime="application/pdf",
                            key="nav_dl_pdf",
                            width="stretch",
                        )
                if "Model Training" in pages_map:
                    if st.button("Open Model Training", key="nav_go_train", type="secondary", width="stretch"):
                        st.switch_page(pages_map["Model Training"])

        with c_profile:
            with st.popover("👤 Retention Ops", width="stretch"):
                st.markdown("**Retention Operations**")
                st.caption("Workspace: ChurnLens Enterprise")
                st.markdown(f"- **Active Theme:** `{theme.title()}`")
                st.markdown(f"- **Predictions Stored:** `{len(hist_df):,}`")
                st.markdown(f"- **Model Status:** `{'Ready' if models_exist() else 'Pending'}`")
                if "Churn Prediction" in pages_map:
                    if st.button("New Churn Prediction", key="nav_go_predict", type="primary", width="stretch"):
                        st.switch_page(pages_map["Churn Prediction"])

        # Live Global Search Results Panel
        if search_q and search_q.strip():
            results = search_workspace(search_q, nav_items, df=df, hist_df=hist_df)
            with GlassCard(
                title=f"Search Results for “{search_q.strip()}”",
                subtitle="Matching workspace pages, customer accounts, and stored predictions",
            ):
                has_any = False
                if results["pages"]:
                    has_any = True
                    st.markdown("**Matching Pages**")
                    p_cols = st.columns(min(4, len(results["pages"])))
                    for idx, (lbl, _p, k) in enumerate(results["pages"][:4]):
                        with p_cols[idx]:
                            if lbl in pages_map and st.button(f"Open {lbl}", key=f"search_jump_{k}", type="secondary", width="stretch"):
                                st.switch_page(pages_map[lbl])

                if not results["history"].empty:
                    has_any = True
                    st.markdown("**Matching Prediction History**")
                    DataTable(
                        results["history"][["customer_id", "model_name", "churn_status", "churn_score", "risk_category"]]
                    )

                if not results["dataset"].empty:
                    has_any = True
                    st.markdown("**Matching Customers in Dataset**")
                    DataTable(results["dataset"])

                if not has_any:
                    st.caption("No pages, customer records, or predictions matched your query.")
