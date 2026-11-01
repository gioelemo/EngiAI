"""How 3D models look: one set of controls, on Settings and beside each model.

The look (color, material, opacity, auto-rotate) is a per-user preference,
saved to the database and applied to every STL viewer. The same controls
appear on the Settings page and in a popover next to each model in the chat,
so a model can be adjusted where it is being looked at.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.ui.chat_management import get_db

MATERIALS = ["material", "flat", "wireframe"]


def _save(setting: str, widget: str) -> None:
    value = st.session_state[widget]
    get_db().set_setting(setting, value)
    st.session_state[setting] = value


def _bound(prefix: str, setting: str) -> dict[str, Any]:
    """Widget arguments that keep this copy of a control in step with the setting.

    The widget's state is reset from the setting on every run. Without that,
    two copies on one page (a popover per model) would each keep the value it
    last showed, and contradict the other after a change.
    """
    widget = f"{prefix}_{setting}"
    st.session_state[widget] = st.session_state[setting]
    return {"key": widget, "on_change": _save, "args": (setting, widget)}


def render_view_controls(prefix: str) -> None:
    """The four look controls; ``prefix`` keeps each copy's widget keys apart."""
    left, right = st.columns(2)
    with left:
        st.color_picker(
            "Color",
            help="Choose a color for your 3D models",
            **_bound(prefix, "stl_color"),
        )
        st.slider(
            "Opacity",
            min_value=0.0,
            max_value=1.0,
            step=0.1,
            **_bound(prefix, "stl_opacity"),
        )
    with right:
        st.selectbox("Material", MATERIALS, **_bound(prefix, "stl_material"))
        st.toggle("Auto-rotate", **_bound(prefix, "stl_auto_rotate"))
