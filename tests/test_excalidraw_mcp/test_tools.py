"""Tests for the tool bodies.

These assert the *contract the model sees*: every tool returns a JSON string,
and a rejected input comes back as a readable error rather than an exception
escaping into the transport.
"""

import json

import pytest

from excalidraw_mcp_server import tools
from excalidraw_mcp_server.scene import SUPPORTED_TYPES, SceneStore

RECT = '[{"type":"rectangle","x":0,"y":0,"width":100,"height":50}]'


@pytest.fixture
def store():
    return SceneStore()


@pytest.mark.unit
def test_every_tool_returns_parseable_json(store):
    outputs = [
        tools.draw_elements(store, RECT),
        tools.get_canvas(store),
        tools.delete_elements(store, "el-0"),
        tools.clear_canvas(store),
    ]
    for out in outputs:
        assert isinstance(json.loads(out), dict)


@pytest.mark.unit
def test_draw_reports_the_ids_it_assigned(store):
    assert json.loads(tools.draw_elements(store, RECT))["ids"] == ["el-0"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "payload",
    ['{"type":"rectangle"}', "[{bad}]", '[{"type":"banana"}]'],
)
def test_bad_input_becomes_an_error_result_not_an_exception(store, payload):
    """An exception here would surface as a transport error with no guidance;
    the model needs a message it can act on."""
    result = json.loads(tools.draw_elements(store, payload))
    assert result["ok"] is False
    assert result["error"]


@pytest.mark.unit
def test_delete_with_blank_ids_is_an_error_result(store):
    assert json.loads(tools.delete_elements(store, " , "))["ok"] is False


@pytest.mark.unit
def test_get_canvas_includes_elements_by_default(store):
    tools.draw_elements(store, RECT)
    assert "elements" in json.loads(tools.get_canvas(store))


@pytest.mark.unit
def test_get_canvas_can_omit_elements(store):
    """The summary alone answers "is the canvas empty" without the payload."""
    tools.draw_elements(store, RECT)
    payload = json.loads(tools.get_canvas(store, include_elements=False))
    assert "elements" not in payload
    assert payload["count"] == 1


@pytest.mark.unit
def test_canvas_id_routes_to_separate_scenes(store):
    tools.draw_elements(store, RECT, canvas_id="chat-a")
    assert json.loads(tools.get_canvas(store, canvas_id="chat-b"))["count"] == 0


@pytest.mark.unit
def test_source_is_carried_through_to_the_summary(store):
    tools.draw_elements(store, RECT, canvas_id="c", source="user")
    assert json.loads(tools.get_canvas(store, canvas_id="c"))["synced_from_ui_at"]


@pytest.mark.unit
def test_read_me_documents_every_supported_type():
    """If a type is accepted but undocumented, the model will never emit it."""
    text = tools.read_me()
    for element_type in SUPPORTED_TYPES:
        assert element_type in text, f"{element_type} missing from the cheatsheet"


@pytest.mark.unit
def test_read_me_does_not_promise_unsupported_types():
    """The reverse: documenting `image` would earn a rejection every time."""
    text = tools.read_me().lower()
    for absent in ("embeddable", "iframe", "magicframe"):
        assert absent not in text


@pytest.mark.unit
def test_read_me_survives_a_missing_cheatsheet(monkeypatch, tmp_path):
    """A mis-built image must not take the tool down."""
    monkeypatch.setattr(tools, "_CHEATSHEET", tmp_path / "nope.md")
    assert "rectangle" in tools.read_me()
