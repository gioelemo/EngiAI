"""The 3D viewer's look controls, shared by Settings and each model's popover."""

from __future__ import annotations

import contextlib
from unittest.mock import MagicMock, patch

import pytest

with contextlib.suppress(ImportError):
    from streamlit.testing.v1 import AppTest


def _two_copies():
    import streamlit as st

    from src.ui.stl_view import render_view_controls

    for setting, default in {
        "stl_color": "#0069B4",
        "stl_material": "material",
        "stl_opacity": 1.0,
        "stl_auto_rotate": True,
    }.items():
        st.session_state.setdefault(setting, default)
    render_view_controls("first")
    render_view_controls("second")


@pytest.mark.unit
def test_a_change_in_one_copy_is_saved_and_shown_by_the_other():
    """Two models in a chat each have a popover; they must not disagree."""
    db = MagicMock()
    with patch("src.ui.stl_view.get_db", return_value=db):
        app = AppTest.from_function(_two_copies, default_timeout=60).run()
        app.selectbox(key="first_stl_material").set_value("wireframe").run()

    assert not app.exception
    db.set_setting.assert_called_once_with("stl_material", "wireframe")
    assert app.session_state["stl_material"] == "wireframe"
    assert app.selectbox(key="second_stl_material").value == "wireframe"


@pytest.mark.unit
def test_every_control_starts_on_the_setting():
    app = AppTest.from_function(_two_copies, default_timeout=60).run()

    assert app.color_picker(key="second_stl_color").value == "#0069B4"
    assert app.slider(key="second_stl_opacity").value == 1.0
    assert app.toggle(key="second_stl_auto_rotate").value is True
