"""Tests for the whiteboard <-> canvas-server hop.

The overriding property is that none of it can break a chat turn: the canvas is
a side feature and its server is optional, so every failure mode must degrade
to "leave the whiteboard alone" rather than cost the user an answer.
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from src.ui.canvas_sync import (
    CANVAS_TOOL_NAMES,
    pull_scene,
    push_scene,
    scene_fingerprint,
    turn_touched_canvas,
)

RECT = {"type": "rectangle", "id": "el-0", "x": 0, "y": 0, "width": 10, "height": 10}


def _tool_message(name):
    """A stand-in ToolMessage.

    MagicMock(name=...) sets the *mock's* name rather than an attribute, so
    .name has to be assigned afterwards -- easy to get wrong and end up
    asserting nothing.
    """
    message = MagicMock()
    message.name = name
    return message


def _client_returning(raw):
    client = MagicMock()
    client.call_tool_sync.return_value = raw
    return client


def _with_client(client, enabled=True):
    return patch("src.ui.canvas_sync._client", return_value=client if enabled else None)


# --------------------------------------------------------------------------
# which turns are worth a round trip
# --------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("tool", sorted(CANVAS_TOOL_NAMES))
def test_a_drawing_tool_marks_the_turn(tool):
    assert turn_touched_canvas([_tool_message(tool)]) is True


@pytest.mark.unit
def test_reading_the_canvas_does_not_mark_the_turn():
    """get_canvas cannot change the scene, so it needs no pull."""
    assert turn_touched_canvas([_tool_message("get_canvas")]) is False


@pytest.mark.unit
def test_an_unrelated_turn_does_not_mark_it():
    assert turn_touched_canvas([_tool_message("optimize_design")]) is False


@pytest.mark.unit
def test_messages_without_a_name_are_ignored():
    """AIMessage and HumanMessage have no .name; only ToolMessages do."""
    assert turn_touched_canvas([object(), MagicMock(spec=[])]) is False


# --------------------------------------------------------------------------
# pulling
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_pull_returns_the_elements():
    client = _client_returning(json.dumps({"count": 1, "elements": [RECT]}))
    with _with_client(client):
        assert pull_scene("chat-1") == [RECT]


@pytest.mark.unit
def test_pull_asks_for_the_right_canvas():
    client = _client_returning(json.dumps({"elements": []}))
    with _with_client(client):
        pull_scene("chat-42")

    assert client.call_tool_sync.call_args.kwargs["canvas_id"] == "chat-42"


@pytest.mark.unit
def test_an_empty_scene_is_not_the_same_as_a_failure():
    """[] must clear the whiteboard; None must leave it alone.

    Conflating them would make a server hiccup silently wipe a drawing, or an
    intentional clear_canvas fail to take effect.
    """
    client = _client_returning(json.dumps({"elements": []}))
    with _with_client(client):
        assert pull_scene("chat-1") == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "raw",
    [
        "not json at all",
        json.dumps({"ok": False, "error": "boom"}),  # a tool-level failure
        json.dumps({"elements": "not-a-list"}),
        json.dumps(["unexpected", "shape"]),
    ],
)
def test_a_bad_response_pulls_nothing_rather_than_raising(raw):
    """call_tool_sync turns failures into error strings, not exceptions."""
    with _with_client(_client_returning(raw)):
        assert pull_scene("chat-1") is None


@pytest.mark.unit
def test_a_server_that_raises_pulls_nothing():
    client = MagicMock()
    client.call_tool_sync.side_effect = OSError("connection refused")
    with _with_client(client):
        assert pull_scene("chat-1") is None


@pytest.mark.unit
def test_pull_is_a_no_op_when_the_canvas_is_disabled():
    with _with_client(None, enabled=False):
        assert pull_scene("chat-1") is None


# --------------------------------------------------------------------------
# pushing
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_push_replaces_and_marks_the_scene_as_the_users():
    """source="user" is what makes the server stamp synced_from_ui_at.

    That is how the agent knows how stale its view of the user's drawing is;
    mode="replace" because the UI is asserting the whole scene, not adding.
    """
    client = _client_returning(json.dumps({"ok": True}))
    with _with_client(client):
        assert push_scene("chat-1", [RECT]) is True

    kwargs = client.call_tool_sync.call_args.kwargs
    assert kwargs["mode"] == "replace"
    assert kwargs["source"] == "user"
    assert json.loads(kwargs["elements"]) == [RECT]


@pytest.mark.unit
def test_a_rejected_push_reports_failure_rather_than_raising():
    client = _client_returning(json.dumps({"ok": False, "error": "too many elements"}))
    with _with_client(client):
        assert push_scene("chat-1", [RECT]) is False


@pytest.mark.unit
def test_a_server_that_raises_fails_the_push_quietly():
    client = MagicMock()
    client.call_tool_sync.side_effect = OSError("connection refused")
    with _with_client(client):
        assert push_scene("chat-1", [RECT]) is False


@pytest.mark.unit
def test_push_is_a_no_op_when_the_canvas_is_disabled():
    with _with_client(None, enabled=False):
        assert push_scene("chat-1", [RECT]) is False


# --------------------------------------------------------------------------
# fingerprint
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_the_same_scene_fingerprints_the_same():
    assert scene_fingerprint([RECT]) == scene_fingerprint([dict(RECT)])


@pytest.mark.unit
def test_a_changed_scene_fingerprints_differently():
    assert scene_fingerprint([RECT]) != scene_fingerprint([RECT, RECT])


@pytest.mark.unit
def test_key_order_does_not_change_the_fingerprint():
    """Otherwise a round trip through the server would look like a change."""
    reordered = {k: RECT[k] for k in reversed(list(RECT))}
    assert scene_fingerprint([RECT]) == scene_fingerprint([reordered])


@pytest.mark.unit
def test_empty_and_none_share_a_fingerprint():
    assert scene_fingerprint([]) == scene_fingerprint(None)


@pytest.mark.unit
def test_an_unserializable_element_does_not_raise():
    """Belt and braces: a fingerprint failure would break a whole turn."""
    assert scene_fingerprint([{"type": "rectangle", "x": object()}])


# --------------------------------------------------------------------------
# where the sync points sit in a turn
# --------------------------------------------------------------------------


def _process_user_input_source() -> str:
    """The body of process_user_input, read as text.

    Read rather than imported: src.ui.streamlit_app cannot be imported directly
    because of the pre-existing chat <-> streamlit_app cycle, and the ordering
    these tests care about is a property of the source anyway.
    """
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[2] / "src" / "ui" / "streamlit_app.py"
    ).read_text()
    start = source.index("def process_user_input(")
    end = source.index("\ndef ", start + 1)
    return source[start:end]


@pytest.mark.unit
def test_the_pull_runs_before_every_early_return():
    """Placement, asserted against the source.

    process_user_input returns early in several places -- most importantly the
    CLI confirmation branch. A pull placed near the st.rerun() at the end would
    silently lose a drawing whenever the same turn also asked to run a command:
    a bug that shows up only in one interactive sequence and never in a unit
    test of the functions themselves.
    """
    source = _process_user_input_source()

    assert source.index("_pull_canvas_after_turn(") < source.index(
        "check_streamlit_interrupt()"
    ), "the canvas pull must happen before the confirmation branch can return"


@pytest.mark.unit
def test_the_push_runs_before_the_agent_is_invoked():
    """Otherwise the agent's get_canvas would miss what the user just sent."""
    source = _process_user_input_source()

    assert source.index("_push_canvas_before_turn(") < source.index(
        "st.session_state.agent.invoke("
    )
