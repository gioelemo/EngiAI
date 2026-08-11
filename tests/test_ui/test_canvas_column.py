"""Tests for the whiteboard export handshake in ``chat._render_canvas_column``.

This is where two bugs lived that the 0.2.0 component adoption exposed and
fixes, so they get regression cover rather than being fixed silently:

* the "Canvas is empty" warning was unreachable, and
* sending the same unmodified drawing twice did nothing at all.
"""

from unittest.mock import patch

import pytest

from src.ui import chat
from tests.test_ui.conftest import make_st

_PNG = "data:image/png;base64,AAAA"


def _render(st, component_value, *, send_clicked=False):
    """Run the canvas column with the component returning ``component_value``.

    ``st.button`` is pinned rather than left as a bare MagicMock: a MagicMock is
    truthy, so the "Send to Chat" branch would fire on every render and re-arm
    the export flag.
    """
    st.button.return_value = send_clicked
    st.text_input.return_value = ""
    with (
        patch("src.ui.chat.st", st),
        patch(
            "src.ui.chat.get_excalidraw_whiteboard", return_value=component_value
        ) as component,
    ):
        chat._render_canvas_column()
    return component


@pytest.mark.unit
def test_a_drawing_is_queued_for_the_chat():
    st = make_st()
    _render(st, {"png": _PNG, "elements": "[]", "exported_at": "t1"})

    assert st.session_state.get("pending_canvas_export")["png"] == _PNG
    st.warning.assert_not_called()


@pytest.mark.unit
def test_an_empty_canvas_warns_instead_of_queueing():
    """The branch that was unreachable under 0.1.x.

    The trigger flag is consumed before the component renders, so a falsy
    return arrived one run too late to distinguish "empty" from "nothing
    happened". 0.2.0 reports png=None on a truthy payload, which is what makes
    the case detectable at all.
    """
    st = make_st()
    _render(st, {"png": None, "elements": "[]", "exported_at": "t1"})

    st.warning.assert_called_once()
    assert "empty" in st.warning.call_args[0][0].lower()
    assert st.session_state.get("pending_canvas_export") is None


@pytest.mark.unit
def test_the_same_drawing_can_be_sent_twice():
    """Previously a silent no-op: the dedup key was the whole payload.

    Re-sending an unchanged drawing produced no message and no warning, so the
    button simply appeared to do nothing.
    """
    st = make_st()
    _render(st, {"png": _PNG, "elements": "[]", "exported_at": "t1"})
    del st.session_state["pending_canvas_export"]

    # Same image, new export -> exported_at differs.
    _render(st, {"png": _PNG, "elements": "[]", "exported_at": "t2"})

    assert st.session_state.get("pending_canvas_export") is not None


@pytest.mark.unit
def test_a_rerun_with_an_unchanged_export_does_not_requeue():
    """Streamlit re-renders constantly; only a NEW export should count."""
    st = make_st()
    payload = {"png": _PNG, "elements": "[]", "exported_at": "t1"}
    _render(st, payload)
    del st.session_state["pending_canvas_export"]

    _render(st, payload)  # same exported_at, e.g. an unrelated widget rerun

    assert st.session_state.get("pending_canvas_export") is None


@pytest.mark.unit
def test_no_export_yet_is_quiet():
    st = make_st()
    _render(st, None)

    assert st.session_state.get("pending_canvas_export") is None
    st.warning.assert_not_called()


@pytest.mark.unit
def test_the_trigger_flag_is_consumed_before_rendering():
    """It must not survive into the next run, or the export would repeat."""
    st = make_st(trigger_canvas_export=True)
    component = _render(st, None)

    assert component.call_args[1]["trigger_export"] is True
    assert st.session_state.get("trigger_canvas_export") is False


@pytest.mark.unit
def test_the_send_button_arms_an_export_and_reruns():
    st = make_st()
    _render(st, None, send_clicked=True)

    assert st.session_state.get("trigger_canvas_export") is True
    st.rerun.assert_called_once()


@pytest.mark.unit
def test_a_typed_message_is_carried_with_the_drawing():
    st = make_st()
    st.text_input.return_value = "look at this beam"
    with (
        patch("src.ui.chat.st", st),
        patch("src.ui.chat.get_excalidraw_whiteboard", return_value=None),
    ):
        st.button.return_value = True
        chat._render_canvas_column()

    assert st.session_state.get("canvas_custom_message") == "look at this beam"
