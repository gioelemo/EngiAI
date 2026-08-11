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


def _render(st, component_value, *, send_clicked=False, message=""):
    """Run the canvas column with the component returning ``component_value``.

    ``st.button`` and ``st.text_input`` are pinned rather than left as bare
    MagicMocks: a MagicMock is truthy, so the "Send to Chat" branch would fire
    on every render and re-arm the export flag, and the message box would look
    permanently filled.
    """
    st.button.return_value = send_clicked
    st.text_input.return_value = message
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
def test_a_typed_message_is_stashed_for_the_next_export():
    st = make_st()
    _render(st, None, send_clicked=True, message="look at this beam")

    assert st.session_state.get("canvas_custom_message") == "look at this beam"


# --------------------------------------------------------------------------
# review of #380
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_a_legacy_empty_export_still_warns():
    """The one path the 0.1.x compat shim exists for.

    normalize_component_value("") yields exported_at=None and png=None. With
    None as the "nothing processed yet" default those compare equal, the block
    is skipped, and an empty send is silently a no-op again -- the exact bug
    this PR fixes, reintroduced on the legacy path.
    """
    st = make_st()
    _render(st, {"png": None, "elements": "[]", "exported_at": None})

    st.warning.assert_called_once()
    assert st.session_state.get("pending_canvas_export") is None


@pytest.mark.unit
def test_a_legacy_drawing_is_queued():
    """0.1.x has no exported_at, so the png stands in as the dedup key."""
    st = make_st()
    _render(st, {"png": _PNG, "elements": "[]", "exported_at": None})

    assert st.session_state.get("pending_canvas_export")["png"] == _PNG


@pytest.mark.unit
def test_clearing_the_message_box_clears_the_stashed_message():
    """A stale caption must not attach itself to a later, unrelated drawing.

    The message is only cleared after a SUCCESSFUL export, so typing "hello",
    sending on an empty canvas, then clearing the box and sending a real
    drawing used to attach "hello" to it. Reachable now that an empty send
    warns rather than doing nothing.
    """
    st = make_st()
    _render(st, None, send_clicked=True, message="hello")
    assert st.session_state.get("canvas_custom_message") == "hello"

    _render(st, None, send_clicked=True, message="")
    assert st.session_state.get("canvas_custom_message") is None
