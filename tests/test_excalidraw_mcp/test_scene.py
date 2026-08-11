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
    """With state_dir unset, nothing is written and nothing is read back.

    The read-back half matters: a store that quietly picked up a directory
    would leak scenes between unrelated runs.
    """
    (tmp_path / "pre-existing.json").write_text(json.dumps({"elements": [RECT]}))

    store = SceneStore()
    store.draw("c", parse_elements(dumps(RECT)))

    assert list(tmp_path.glob("*.json")) == [tmp_path / "pre-existing.json"]
    assert store.get("pre-existing").elements == []


# --------------------------------------------------------------------------
# mutations must not create canvases either (review of #379)
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_delete_on_an_unknown_canvas_does_not_evict_a_real_one():
    """Same hazard get() was fixed for: _touch creates, and creating evicts.

    delete_elements(canvas_id="typo") would otherwise insert an entry, count it
    towards max_scenes, and drop somebody's drawing.
    """
    store = SceneStore(max_scenes=2)
    store.draw("a", parse_elements(dumps(RECT)))
    store.draw("b", parse_elements(dumps(RECT)))

    result = store.delete("typo-id", ["el-0"])

    assert result == {"ok": True, "deleted": 0, "missing": ["el-0"], "total": 0}
    assert len(store.get("a").elements) == 1
    assert len(store.get("b").elements) == 1


@pytest.mark.unit
def test_clear_on_an_unknown_canvas_does_not_evict_a_real_one():
    store = SceneStore(max_scenes=2)
    store.draw("a", parse_elements(dumps(RECT)))
    store.draw("b", parse_elements(dumps(RECT)))

    assert store.clear("never-drawn-on") == {"ok": True, "cleared": 0, "total": 0}
    assert len(store.get("a").elements) == 1
    assert len(store.get("b").elements) == 1


@pytest.mark.unit
def test_clear_on_an_unknown_canvas_writes_no_state_file(tmp_path):
    """It would otherwise persist an empty scene for a canvas that never was."""
    store = SceneStore(state_dir=str(tmp_path))
    store.clear("never-drawn-on")
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.unit
def test_a_rejected_oversize_draw_does_not_evict(monkeypatch):
    """The cap is checked before _touch, so a refused payload costs nothing."""
    monkeypatch.setattr(scene_mod, "MAX_ELEMENTS", 2)
    store = SceneStore(max_scenes=2)
    store.draw("a", parse_elements(dumps(RECT)))
    store.draw("b", parse_elements(dumps(RECT)))

    with pytest.raises(SceneError, match="over the 2 limit"):
        store.draw("c", parse_elements(dumps(RECT, RECT, RECT)))

    assert len(store.get("a").elements) == 1
    assert len(store.get("b").elements) == 1


# --------------------------------------------------------------------------
# source validation
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_an_unknown_source_is_rejected():
    """source drives synced_from_ui_at, so a model must not be able to set it.

    Claiming source="user" would make get_canvas report a sync that never
    happened, and the agent would believe it had seen the user's drawing.
    """
    store = SceneStore()
    with pytest.raises(SceneError, match="source must be one of"):
        store.draw("c", parse_elements(dumps(RECT)), source="the-user-i-promise")


@pytest.mark.unit
@pytest.mark.parametrize("source", ["agent", "user"])
def test_valid_sources_are_accepted(source):
    store = SceneStore()
    assert store.draw("c", parse_elements(dumps(RECT)), source=source)["ok"] is True


# --------------------------------------------------------------------------
# restore bounds and ordering
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_restore_is_capped_at_max_scenes(tmp_path):
    """_touch only trims when a NEW canvas is created, so an unbounded restore
    would leave a process permanently over the cap."""
    seed = SceneStore(state_dir=str(tmp_path))
    for i in range(5):
        seed.draw(f"c{i}", parse_elements(dumps(RECT)))

    restored = SceneStore(max_scenes=2, state_dir=str(tmp_path))
    assert len(restored._scenes) == 2


@pytest.mark.unit
def test_restore_keeps_the_most_recently_updated(tmp_path):
    """Filename order would be arbitrary, so the first eviction after a restart
    could drop the drawing the user was just working on."""
    seed = SceneStore(state_dir=str(tmp_path))
    for name in ("zebra", "apple"):  # 'apple' sorts first but is written last
        seed.draw(name, parse_elements(dumps(RECT)))

    restored = SceneStore(max_scenes=1, state_dir=str(tmp_path))
    assert list(restored._scenes) == ["apple"]


@pytest.mark.unit
def test_a_state_file_with_invalid_elements_is_skipped(tmp_path):
    """Trusting the file would make every later get_canvas raise from bounds()."""
    (tmp_path / "corrupt.json").write_text(
        json.dumps({"elements": [{"type": "rectangle", "x": "not-a-number"}]})
    )
    (tmp_path / "fine.json").write_text(json.dumps({"elements": [RECT]}))

    store = SceneStore(state_dir=str(tmp_path))

    assert store.get("corrupt").elements == []
    assert len(store.get("fine").elements) == 1
    store.get("fine").bounds()  # must not raise


# --------------------------------------------------------------------------
# env parsing
# --------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("junk", ["64x", "", "   ", "lots"])
def test_a_malformed_cap_falls_back_instead_of_crashing(monkeypatch, junk):
    """These are read at import; raising would restart-loop the container."""
    monkeypatch.setenv("CANVAS_MAX_SCENES", junk)
    assert scene_mod._int_env("CANVAS_MAX_SCENES", 64) == 64


@pytest.mark.unit
def test_a_valid_cap_is_honoured(monkeypatch):
    monkeypatch.setenv("CANVAS_MAX_SCENES", "7")
    assert scene_mod._int_env("CANVAS_MAX_SCENES", 64) == 7


# --------------------------------------------------------------------------
# bindings and points (review of #379)
# --------------------------------------------------------------------------

ARROW = {
    "type": "arrow",
    "x": 0,
    "y": 0,
    "width": 100,
    "height": 0,
    "points": [[0, 0], [100, 0]],
}


@pytest.mark.unit
def test_an_arrow_bound_to_an_unknown_id_is_rejected():
    """The likeliest real failure, and the only one that used to report ok.

    The cheatsheet pushes bindings hard, so a hallucinated elementId is easy to
    produce -- and an arrow bound to nothing renders as a stray line while the
    tool claims success.
    """
    store = SceneStore()
    els = parse_elements(
        json.dumps([{**ARROW, "startBinding": {"elementId": "ghost"}}])
    )
    with pytest.raises(SceneError, match="not on the canvas"):
        store.draw("c", els)


@pytest.mark.unit
def test_an_arrow_may_bind_to_a_shape_later_in_the_same_payload():
    """Elements arrive as one array; ordering within it should not matter."""
    store = SceneStore()
    els = parse_elements(
        json.dumps(
            [
                {**ARROW, "id": "a1", "endBinding": {"elementId": "b1"}},
                {**RECT, "id": "b1"},
            ]
        )
    )
    assert store.draw("c", els)["ok"] is True


@pytest.mark.unit
def test_an_arrow_may_bind_to_a_shape_already_on_the_canvas():
    store = SceneStore()
    store.draw("c", parse_elements(json.dumps([{**RECT, "id": "b1"}])))
    els = parse_elements(json.dumps([{**ARROW, "endBinding": {"elementId": "b1"}}]))
    assert store.draw("c", els)["ok"] is True


@pytest.mark.unit
def test_replace_invalidates_bindings_to_elements_it_removed():
    """Otherwise replace could leave an arrow bound to something now gone."""
    store = SceneStore()
    store.draw("c", parse_elements(json.dumps([{**RECT, "id": "b1"}])))
    els = parse_elements(json.dumps([{**ARROW, "endBinding": {"elementId": "b1"}}]))
    with pytest.raises(SceneError, match="not on the canvas"):
        store.draw("c", els, mode="replace")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("points", "expected"),
    [
        ([[0, 0]], "at least two"),
        ("nope", "at least two"),
        ([[0, 0], [1]], "malformed point"),
        ([[0, 0], ["a", 1]], "non-numeric point"),
    ],
)
def test_malformed_points_are_rejected(points, expected):
    with pytest.raises(SceneError, match=expected):
        parse_elements(json.dumps([{**ARROW, "points": points}]))


@pytest.mark.unit
def test_numeric_strings_in_points_are_coerced():
    el = parse_elements(json.dumps([{**ARROW, "points": [["0", "0"], ["10", "5"]]}]))[0]
    assert el["points"] == [[0.0, 0.0], [10.0, 5.0]]
