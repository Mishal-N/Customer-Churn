"""Feedback components: confirmation modals and toast notifications."""

from __future__ import annotations

from typing import Callable

import streamlit as st

from hooks.use_session import consume_toasts, push_toast


def ToastNotification(message: str, icon: str = "✨", immediate: bool = False) -> None:
    """Display an immediate toast or queue it for display after a rerun."""
    if immediate:
        st.toast(message, icon=icon)
    else:
        push_toast(message, icon=icon)


def render_pending_toasts() -> None:
    """Flush and render any queued toast notifications."""
    for toast in consume_toasts():
        st.toast(toast["message"], icon=toast.get("icon", "✨"))


def ConfirmationModal(
    title: str,
    message: str,
    confirm_label: str = "Confirm",
    on_confirm: Callable[[], None] | None = None,
    danger: bool = True,
) -> None:
    """Render an interactive modal dialog requesting explicit user confirmation."""

    @st.dialog(title)
    def _dialog() -> None:
        if danger:
            st.warning(message)
        else:
            st.info(message)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Cancel", type="secondary", width="stretch"):
                st.rerun()
        with c2:
            if st.button(confirm_label, type="primary", width="stretch"):
                if on_confirm is not None:
                    on_confirm()
                st.rerun()

    _dialog()
