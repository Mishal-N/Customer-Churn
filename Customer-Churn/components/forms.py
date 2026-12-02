"""Reusable form input, select, glass button, and toggle switch wrappers for ChurnLens."""

from __future__ import annotations

from typing import Any, Callable

import streamlit as st


def FormInput(
    label: str,
    kind: str = "text",
    value: Any = "",
    placeholder: str = "",
    min_value: Any = None,
    max_value: Any = None,
    step: Any = None,
    help_text: str = "",
    key: str | None = None,
) -> Any:
    """Consistent styled text, number, or slider input wrapper."""
    if kind == "number":
        return st.number_input(
            label,
            min_value=min_value,
            max_value=max_value,
            value=value,
            step=step,
            help=help_text or None,
            key=key,
        )
    if kind == "slider":
        return st.slider(
            label,
            min_value=min_value,
            max_value=max_value,
            value=value,
            step=step,
            help=help_text or None,
            key=key,
        )
    return st.text_input(
        label,
        value=str(value) if value is not None else "",
        placeholder=placeholder,
        help=help_text or None,
        key=key,
    )


def FormSelect(
    label: str,
    options: list[Any],
    index: int = 0,
    format_func: Callable[[Any], str] | None = None,
    help_text: str = "",
    key: str | None = None,
) -> Any:
    """Consistent styled dropdown selector."""
    kwargs: dict[str, Any] = {
        "options": options,
        "index": index,
        "help": help_text or None,
        "key": key,
    }
    if format_func is not None:
        kwargs["format_func"] = format_func
    return st.selectbox(label, **kwargs)


def ToggleSwitch(
    label: str,
    value: bool = False,
    help_text: str = "",
    key: str | None = None,
) -> bool:
    """Interactive toggle switch for binary controls and attributes."""
    return st.toggle(
        label,
        value=value,
        help=help_text or None,
        key=key,
    )


FormToggle = ToggleSwitch


def GlassButton(
    label: str,
    key: str | None = None,
    variant: str = "primary",
    stretch: bool = True,
    help_text: str = "",
) -> bool:
    """Styled glossy/glass button wrapper."""
    return st.button(
        label,
        key=key,
        type="primary" if variant == "primary" else "secondary",
        width="stretch" if stretch else "content",
        help=help_text or None,
    )
