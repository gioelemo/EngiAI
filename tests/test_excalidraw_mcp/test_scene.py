"""Tests for the canvas scene store.

No MCP SDK anywhere here: scene.py imports nothing from it, which is the reason
the module was split out of server.py.
"""

import json

import pytest

from excalidraw_mcp_server import scene as scene_mod
from excalidraw_mcp_server.scene import Scene, SceneError, SceneStore, parse_elements

RECT = {"type": "rectangle", "x": 0, "y": 0, "width": 100, "height": 50}


def dumps(*elements):
    return json.dumps(list(elements))


# --------------------------------------------------------------------------
# parse_elements
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_parses_a_well_formed_array():
    assert parse_elements(dumps(RECT))[0]["type"] == "rectangle"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ('{"type": "rectangle"}', "must be a JSON ARRAY"),
        ("[{'type': 'rectangle'}]", "not valid JSON"),
        ('[{"type":"rectangle"},]', "not valid JSON"),
        ("[42]", "expected an object"),
        ('[{"type": "banana"}]', "supported types are"),
        ('[{"type": "text", "text": "  "}]', "no 'text'"),
        ('[{"type": "rectangle", "x": "abc"}]', "non-numeric x"),
    ],
)
def test_rejects_malformed_input_with_a_usable_message(payload, expected):
    """The message is the tool result the model reads, so it has to be specific.

    A generic "invalid input" gets retried verbatim; a message naming the
    problem gets fixed.
    """
    with pytest.raises(SceneError, match=expected):
        parse_elements(payload)


@pytest.mark.unit
def test_numeric_strings_are_coerced():
    """Models write "100" for a number often enough to be worth absorbing."""
    el = parse_elements('[{"type":"rectangle","x":"10","y":"20","width":"30"}]')[0]
    assert (el["x"], el["y"], el["width"]) == (10.0, 20.0, 30.0)


@pytest.mark.unit
def test_payload_over_the_byte_cap_is_rejected():
    huge = json.dumps([{"type": "text", "text": "x" * (scene_mod.MAX_BYTES + 10)}])
    with pytest.raises(SceneError, match=r"over the \d+ limit"):
        parse_elements(huge)


@pytest.mark.unit
def test_non_string_payload_is_rejected():
    with pytest.raises(SceneError, match="JSON array string"):
        parse_elements([RECT])  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# drawing
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_append_is_the_default_and_accumulates():
    store = SceneStore()
    store.draw("c", parse_elements(dumps(RECT)))
    result = store.draw("c", parse_elements(dumps(RECT)))
    assert result["mode"] == "append"
    assert result["total"] == 2


@pytest.mark.unit
def test_replace_swaps_the_whole_scene():
    store = SceneStore()
    store.draw("c", parse_elements(dumps(RECT, RECT)))
    result = store.draw("c", parse_elements(dumps(RECT)), mode="replace")
    assert result["total"] == 1


@pytest.mark.unit
def test_unknown_mode_is_rejected():
    store = SceneStore()
    with pytest.raises(SceneError, match="mode must be"):
        store.draw("c", parse_elements(dumps(RECT)), mode="sideways")


@pytest.mark.unit
def test_ids_are_assigned_when_missing():
    store = SceneStore()
    assert store.draw("c", parse_elements(dumps(RECT, RECT)))["ids"] == ["el-0", "el-1"]


@pytest.mark.unit
def test_supplied_ids_are_kept():
    store = SceneStore()
    els = parse_elements(json.dumps([{**RECT, "id": "beam"}]))
    assert store.draw("c", els)["ids"] == ["beam"]


@pytest.mark.unit
def test_a_colliding_id_is_replaced_rather_than_overwriting():
    """Two elements sharing an id would make delete and arrow binding ambiguous."""
    store = SceneStore()
    store.draw("c", parse_elements(json.dumps([{**RECT, "id": "beam"}])))
    assigned = store.draw("c", parse_elements(json.dumps([{**RECT, "id": "beam"}])))

    assert assigned["ids"] != ["beam"]
    ids = [el["id"] for el in store.get("c").elements]
    assert len(ids) == len(set(ids))


@pytest.mark.unit
def test_ids_stay_unique_when_generated_alongside_a_matching_supplied_id():
    """Guards the counter against colliding with a literal "el-N" from the model."""
    store = SceneStore()
    els = parse_elements(json.dumps([{**RECT, "id": "el-1"}, RECT, RECT]))
    ids = store.draw("c", els)["ids"]
    assert len(set(ids)) == 3


@pytest.mark.unit
def test_element_cap_is_enforced(monkeypatch):
    monkeypatch.setattr(scene_mod, "MAX_ELEMENTS", 2)
    store = SceneStore()
    with pytest.raises(SceneError, match="over the 2 limit"):
        store.draw("c", parse_elements(dumps(RECT, RECT, RECT)))


@pytest.mark.unit
def test_the_cap_counts_what_is_already_on_the_canvas(monkeypatch):
    monkeypatch.setattr(scene_mod, "MAX_ELEMENTS", 2)
    store = SceneStore()
    store.draw("c", parse_elements(dumps(RECT, RECT)))
    with pytest.raises(SceneError, match="over the 2 limit"):
        store.draw("c", parse_elements(dumps(RECT)))


@pytest.mark.unit
def test_replace_measures_against_the_new_scene_not_the_old(monkeypatch):
    """Otherwise a full canvas could never be replaced, only cleared first."""
    monkeypatch.setattr(scene_mod, "MAX_ELEMENTS", 2)
    store = SceneStore()
    store.draw("c", parse_elements(dumps(RECT, RECT)))
    assert store.draw("c", parse_elements(dumps(RECT)), mode="replace")["total"] == 1


# --------------------------------------------------------------------------
# reading, deleting, clearing
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_canvases_are_isolated():
    store = SceneStore()
    store.draw("a", parse_elements(dumps(RECT)))
    assert store.get("b").elements == []


@pytest.mark.unit
def test_delete_reports_missing_ids():
    store = SceneStore()
    store.draw("c", parse_elements(json.dumps([{**RECT, "id": "keep"}])))
    result = store.delete("c", ["keep", "ghost"])
    assert result["deleted"] == 1
    assert result["missing"] == ["ghost"]


@pytest.mark.unit
def test_delete_with_no_usable_ids_is_rejected():
    store = SceneStore()
    with pytest.raises(SceneError, match="no ids given"):
        store.delete("c", [" ", ""])


@pytest.mark.unit
def test_clear_empties_the_canvas():
    store = SceneStore()
    store.draw("c", parse_elements(dumps(RECT, RECT)))
    assert store.clear("c") == {"ok": True, "cleared": 2, "total": 0}


@pytest.mark.unit
def test_summary_counts_types_and_reports_bounds():
    store = SceneStore()
    store.draw(
        "c",
        parse_elements(
            json.dumps(
                [
                    {"type": "rectangle", "x": 0, "y": 0, "width": 100, "height": 50},
                    {"type": "ellipse", "x": 200, "y": 100, "width": 50, "height": 50},
                ]
            )
        ),
    )
    summary = store.get("c").summary()
    assert summary["types"] == {"rectangle": 1, "ellipse": 1}
    assert summary["bounds"] == {
        "min_x": 0.0,
        "min_y": 0.0,
        "max_x": 250.0,
        "max_y": 150.0,
    }


@pytest.mark.unit
def test_bounds_of_an_empty_scene_is_none():
    assert Scene().bounds() is None


@pytest.mark.unit
def test_source_is_recorded_and_user_syncs_are_timestamped():
    """The agent uses synced_from_ui_at to say how stale its view of the user's
    drawing is, so it must only move when the UI actually pushes."""
    store = SceneStore()
    store.draw("c", parse_elements(dumps(RECT)), source="agent")
    assert store.get("c").synced_from_ui_at is None

    store.draw("c", parse_elements(dumps(RECT)), source="user", mode="replace")
    assert store.get("c").synced_from_ui_at is not None


@pytest.mark.unit
def test_version_increments_on_every_mutation():
    store = SceneStore()
    store.draw("c", parse_elements(dumps(RECT)))
    store.delete("c", ["el-0"])
    store.clear("c")
    assert store.get("c").version == 3


# --------------------------------------------------------------------------
# eviction
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_least_recently_used_canvas_is_evicted():
    store = SceneStore(max_scenes=2)
    store.draw("a", parse_elements(dumps(RECT)))
    store.draw("b", parse_elements(dumps(RECT)))
    store.draw("c", parse_elements(dumps(RECT)))

    assert store.get("a").elements == []  # evicted, comes back empty
    assert len(store.get("b").elements) == 1


@pytest.mark.unit
def test_reading_a_canvas_protects_it_from_eviction():
    store = SceneStore(max_scenes=2)
    store.draw("a", parse_elements(dumps(RECT)))
    store.draw("b", parse_elements(dumps(RECT)))
    store.get("a")  # touch
    store.draw("c", parse_elements(dumps(RECT)))

    assert len(store.get("a").elements) == 1
    assert store.get("b").elements == []


@pytest.mark.unit
def test_reading_an_unknown_canvas_does_not_evict_a_real_one():
    """A read must be non-destructive.

    If get() created an entry it would count towards max_scenes, so asking
    about a chat that has not drawn anything -- or a mistyped id -- would
    silently discard somebody else's drawing.
    """
    store = SceneStore(max_scenes=2)
    store.draw("a", parse_elements(dumps(RECT)))
    store.draw("b", parse_elements(dumps(RECT)))

    assert store.get("never-drawn-on").elements == []

    assert len(store.get("a").elements) == 1
    assert len(store.get("b").elements) == 1


# --------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_scenes_survive_a_restart(tmp_path):
    SceneStore(state_dir=str(tmp_path)).draw("chat-1", parse_elements(dumps(RECT)))
    assert len(SceneStore(state_dir=str(tmp_path)).get("chat-1").elements) == 1


@pytest.mark.unit
def test_canvas_ids_cannot_escape_the_state_directory(tmp_path):
    """canvas_id arrives over the wire, so it must stay one path segment."""
    store = SceneStore(state_dir=str(tmp_path / "state"))
    store.draw("../../etc/passwd", parse_elements(dumps(RECT)))

    written = list((tmp_path / "state").glob("*.json"))
    assert len(written) == 1
    assert written[0].parent == tmp_path / "state"
    assert "/" not in written[0].name


@pytest.mark.unit
def test_an_unreadable_state_file_is_skipped_not_fatal(tmp_path):
    (tmp_path / "broken.json").write_text("{not json")
    (tmp_path / "good.json").write_text(json.dumps({"elements": [RECT]}))

    store = SceneStore(state_dir=str(tmp_path))
    assert len(store.get("good").elements) == 1


@pytest.mark.unit
def test_a_read_only_state_dir_does_not_break_drawing(tmp_path, monkeypatch):
    """Persistence is a convenience; losing it must not fail the tool call."""
    store = SceneStore(state_dir=str(tmp_path))

    def boom(*_args, **_kwargs):
        raise OSError("read-only file system")

    monkeypatch.setattr("pathlib.Path.write_text", boom)
    assert store.draw("c", parse_elements(dumps(RECT)))["ok"] is True


@pytest.mark.unit
def test_no_state_dir_means_memory_only(tmp_path):
    store = SceneStore()
    store.draw("c", parse_elements(dumps(RECT)))
    assert not list(tmp_path.glob("*.json"))
