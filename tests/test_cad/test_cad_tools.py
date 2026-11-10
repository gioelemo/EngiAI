"""The CAD agent's tools: what they store, what they refuse, and what they tell the model."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pytest

pytest.importorskip("build123d")

from src.cad.store import By, PartStore, VersionConflict
from src.cad.templates import template_spec
from src.tools.cad_tools import create_cad_tools
from src.ui.database import DatabaseManager

pytestmark = pytest.mark.unit


@dataclass
class _Agent:
    store: PartStore
    conversation_id: str | None = "chat-1"
    model_name: str = "openai:gpt-4.1"
    edit_mode: str = "apply"


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # part files go to outputs/cad/ under it
    return _Agent(PartStore(DatabaseManager(database_url="sqlite:///:memory:")))


@pytest.fixture
def tools(agent):
    return {t.name: t for t in create_cad_tools(agent)}


def _call(tools, name, **args):
    text = tools[name].invoke(args)
    assert "watertight" not in text.lower()  # the benchmark scorer keys on it
    return json.loads(text)


def _plate(tools, **options):
    return _call(
        tools,
        "create_cad_part",
        summary="a plate",
        template="plate",
        template_parameters=options,
    )


# --- Creating -------------------------------------------------------------------------------


def test_a_template_part_is_stored_with_a_preview(tools, agent, tmp_path):
    result = _plate(tools, length=120)

    assert result["success"]
    assert (result["version"], result["size_mm"], result["parameters"]["length"]) == (
        1,
        [120.0, 60.0, 5.0],
        120,
    )
    part = agent.store.part(result["part_id"])
    assert (part.created_by, part.name) == ("agent", "Plate")
    [event] = agent.store.events(part_id=part.id)
    assert (event.kind, event.model, event.mode) == (
        "create",
        "openai:gpt-4.1",
        "apply",
    )
    assert list((tmp_path / "outputs" / "cad" / part.id).glob("*.stl"))


def test_a_spec_builds_like_a_template(tools):
    spec = template_spec("flange")

    result = _call(tools, "create_cad_part", summary="a flange", spec=spec)

    assert result["success"], result
    assert result["size_mm"] == [80.0, 80.0, 10.0]


def test_a_failed_build_returns_the_problems_and_logs_the_attempt(tools, agent):
    spec = template_spec("plate", {"hole_size": "M6", "counterbore": True})

    result = _call(tools, "create_cad_part", summary="thin plate", spec=spec)

    assert not result["success"]
    assert "goes through the part" in result["errors"][0]
    assert result["next"].startswith("Fix exactly these problems")
    assert agent.store.parts("chat-1") == []
    [event] = agent.store.events(conversation_id="chat-1")
    assert (event.kind, event.part_id, event.changes) == (
        "build_failed",
        None,
        {"spec": spec},
    )


@pytest.mark.parametrize(
    "args",
    [{}, {"template": "plate", "spec": {"name": "x"}}],
    ids=["neither", "both"],
)
def test_exactly_one_of_spec_or_template(tools, args):
    result = _call(tools, "create_cad_part", summary="?", **args)

    assert result["errors"] == ["arguments: give either 'spec' or 'template'"]


# --- Reading --------------------------------------------------------------------------------


def test_reading_with_no_part_says_to_create_one(tools):
    result = _call(tools, "get_cad_part")

    assert result["errors"] == ["there is no part in this conversation yet"]


def test_reading_gives_the_spec_and_the_version_to_edit(tools):
    first = _plate(tools)
    second = _call(tools, "create_cad_part", summary="a flange", template="flange")

    latest = _call(tools, "get_cad_part")
    chosen = _call(tools, "get_cad_part", part_id=first["part_id"])

    assert (latest["part_id"], latest["name"]) == (second["part_id"], "Flange")
    assert [p["part_id"] for p in latest["other_parts"]] == [first["part_id"]]
    assert chosen["version"] == 1
    assert chosen["spec"]["parameters"]["length"]["value"] == 100
    assert chosen["history"] == ["create by agent -> v1"]


def test_reading_tells_the_agent_about_the_users_changes_only_once(tools, agent):
    part_id = _plate(tools)["part_id"]
    _user_edit(agent, part_id, 1, length=140)

    first = _call(tools, "get_cad_part", part_id=part_id)

    assert first["history"][-1] == "edit by user -> v2: length: 100 → 140"
    assert agent.store.unsynced_user_changes(part_id) == []


def test_a_part_from_another_conversation_is_unknown(tools, agent):
    part_id = _plate(tools)["part_id"]
    agent.conversation_id = "chat-2"
    own = _plate(tools)["part_id"]

    result = _call(tools, "get_cad_part", part_id=part_id)

    assert result["errors"] == [
        f"there is no part '{part_id}' in this conversation",
        f"its parts are {own}",
    ]


# --- Editing --------------------------------------------------------------------------------


def _user_edit(agent, part_id, base, **options):
    from src.cad.builder import build_part
    from src.cad.store import Built

    built = Built.of(build_part(template_spec("plate", options)))
    agent.store.change(part_id, base, built, By("user"))


def _set_length(tools, part_id, base, value):
    return _call(
        tools,
        "edit_cad_part",
        part_id=part_id,
        base_version=base,
        changes=[{"op": "set", "parameter": "length", "value": value}],
        summary=f"length {value}",
    )


def test_an_edit_makes_a_new_version_and_says_what_changed(tools, agent):
    part_id = _plate(tools)["part_id"]

    result = _set_length(tools, part_id, 1, 150)

    assert (result["version"], result["changed"], result["size_mm"][0]) == (
        2,
        ["length: 100 → 150"],
        150.0,
    )
    event = agent.store.events(part_id=part_id)[-1]
    assert (event.kind, event.actor, event.changes[0]["value"]) == (
        "edit",
        "agent",
        150,
    )


def test_an_edit_of_a_version_the_user_has_changed_is_refused(tools, agent):
    part_id = _plate(tools)["part_id"]
    _user_edit(agent, part_id, 1, length=140)

    result = _set_length(tools, part_id, 1, 150)

    assert result["conflict"]
    assert result["errors"] == [
        "'Plate' is now at v2, not v1",
        "v2 by user: length: 100 → 140",
    ]
    assert "Keep what the user changed" in result["next"]
    assert agent.store.part(part_id).current_version == 2


def test_a_user_edit_saved_while_the_agents_builds_is_a_conflict_too(
    tools, agent, monkeypatch
):
    part_id = _plate(tools)["part_id"]
    change = agent.store.change

    def raced(*_args, **_kwargs):
        monkeypatch.setattr(agent.store, "change", change)
        _user_edit(agent, part_id, 1, length=140)
        raise VersionConflict(part_id, 1, 2)

    monkeypatch.setattr(agent.store, "change", raced)

    result = _set_length(tools, part_id, 1, 150)

    assert result["errors"][0] == "'Plate' is now at v2, not v1"


def test_an_edit_that_changes_nothing_is_refused(tools):
    part_id = _plate(tools)["part_id"]

    result = _set_length(tools, part_id, 1, 100)

    assert result["errors"] == ["these changes leave the part exactly as it is"]


def test_a_failed_edit_logs_the_changes_it_tried(tools, agent):
    part_id = _plate(tools)["part_id"]

    result = _set_length(tools, part_id, 1, 1)

    assert "below its minimum 5" in result["errors"][0]
    event = agent.store.events(part_id=part_id)[-1]
    assert (event.kind, event.base_version) == ("build_failed", 1)
    assert agent.store.part(part_id).current_version == 1


# --- Undo and export -------------------------------------------------------------------------


def test_undo_brings_the_previous_version_back(tools):
    part_id = _plate(tools)["part_id"]
    _set_length(tools, part_id, 1, 150)

    result = _call(tools, "undo_cad_part_change", part_id=part_id, base_version=2)
    again = _call(tools, "undo_cad_part_change", part_id=part_id, base_version=3)

    assert (result["version"], result["restores_version"], result["changed"]) == (
        3,
        1,
        ["length: 150 → 100"],
    )
    assert again["errors"] == [
        "'Plate' is at its first version; there is nothing to undo"
    ]


def test_export_writes_both_files_and_logs_it(tools, agent):
    part_id = _plate(tools)["part_id"]

    result = _call(tools, "export_cad_part", part_id=part_id)

    assert set(result["files"]) == {"step", "stl"}
    assert result["files"]["step"].startswith(f"outputs/cad/{part_id}/")
    event = agent.store.events(part_id=part_id)[-1]
    assert (event.kind, event.changes) == ("export", {"formats": ["step", "stl"]})


def test_export_refuses_a_format_it_cannot_write(tools):
    part_id = _plate(tools)["part_id"]

    result = _call(tools, "export_cad_part", part_id=part_id, formats=["iges"])

    assert result["errors"] == ["cannot export iges; formats are step and stl"]


def test_without_a_conversation_the_tools_refuse_to_guess(tools, agent):
    agent.conversation_id = None

    with pytest.raises(RuntimeError, match="no conversation"):
        tools["get_cad_part"].invoke({})


# --- "Ask me first" ----------------------------------------------------------------------


def test_in_propose_mode_an_edit_is_proposed_and_not_reported_as_made(tools, agent):
    part_id = _plate(tools)["part_id"]
    agent.edit_mode = "propose"

    result = _set_length(tools, part_id, 1, 150)

    assert (result["proposed"], result["applied"]) == (True, False)
    assert result["proposed_changes"] == ["length: 100 → 150"]
    assert result["next"].startswith("PROPOSED, not applied")
    assert agent.store.part(part_id).current_version == 1
    pending = _call(tools, "get_cad_part", part_id=part_id)["pending_proposal"]
    assert pending == {"base_version": 1, "changes": ["length: 100 → 150"]}
    assert agent.store.events(part_id=part_id)[-1].mode == "propose"


def test_in_propose_mode_an_undo_is_proposed_too(tools, agent):
    part_id = _plate(tools)["part_id"]
    _set_length(tools, part_id, 1, 150)
    agent.edit_mode = "propose"

    result = _call(tools, "undo_cad_part_change", part_id=part_id, base_version=2)

    assert result["proposed"]
    assert result["proposed_changes"] == ["length: 150 → 100"]
    assert agent.store.part(part_id).current_version == 2


# --- Optimized designs ---------------------------------------------------------------------


def _saved_design(tmp_path, array, problem="beams2d", forcedist=0.0):
    """A design in outputs/ as optimize_design leaves it, with its conditions."""
    outputs = tmp_path / "outputs"
    outputs.mkdir(exist_ok=True)
    path = outputs / f"{problem}_design_optimized_20261109_120000_000_0.npy"
    np.save(path, array)
    if forcedist is not None:
        record = {
            "schema": 1,
            "problem_type": problem,
            "conditions": {"forcedist": forcedist},
        }
        path.with_suffix(".conditions.json").write_text(json.dumps(record))
    return f"outputs/{path.name}"


def _thin_beam():
    """A half beam whose bottom chord and end post are too thin for an M6 at 300 mm."""
    beam = np.zeros((50, 100))
    beam[:10, :] = 1  # top chord
    beam[47:, :] = 1  # bottom chord, 3 pixels
    beam[:, :10] = 1  # at the symmetry line
    beam[:, 95:] = 1  # end post, 5 pixels
    return beam


def _import(tools, path, **args):
    return _call(tools, "import_design", design_path=path, length=300, **args)


def _part_spec(result, *features, **parameters):
    return {
        "schema_version": 1,
        "name": "Beam",
        "parameters": {
            **result["parameters"],
            "thickness": {"value": 8},
            **{name: {"value": value} for name, value in parameters.items()},
        },
        "features": [result["body"], *features],
    }


def _supports(result, field):
    return [a[field] for a in result["anchors"] if a["kind"] == "support"]


def test_importing_a_design_gives_its_body_and_where_it_is_held(tools, agent, tmp_path):
    path = _saved_design(tmp_path, np.ones((50, 100)))

    result = _import(tools, path)

    assert result["success"], result
    design = agent.store.design(result["design"])
    assert (design.problem, design.source_path, design.conditions) == (
        "beams2d",
        path,
        {"forcedist": 0.0},
    )
    assert result["size_mm"] == [300.0, 75.0]  # mirrored, so 200 by 50 pixels
    assert result["body"]["mirror"] is True
    # Rounded to 0 and 1 before it is traced, a beams2d design's threshold is fixed.
    assert result["parameters"] == {"length": {"value": 300.0}}
    assert [(a["name"], a["at_mm"]) for a in result["anchors"]] == [
        ("left support", [-150.0, -37.5]),
        ("right support", [150.0, -37.5]),
        ("load", [0.0, 37.5]),
    ]
    assert result["anchors"][0]["at"] == ["-0.50000 * length", "-0.12500 * length"]


def test_the_spot_found_for_a_hole_size_builds(tools, tmp_path):
    result = _import(tools, _saved_design(tmp_path, np.ones((50, 100))), hole_size="M6")
    spots = [spot["at"] for spot in _supports(result, "M6")]
    hole = {
        "id": "mounts",
        "type": "hole",
        "on": "design.top",
        "size": "M6",
        "positions": {"points": spots},
    }

    part = _call(
        tools,
        "create_cad_part",
        summary="a mounted beam",
        spec=_part_spec(result, hole),
    )

    assert part["success"], part
    assert all(spot["from_anchor_mm"] < 30 for spot in _supports(result, "M6"))


def test_positions_are_fractions_of_the_length_so_they_follow_it(tools, tmp_path):
    path = _saved_design(tmp_path, _thin_beam())

    long = _import(tools, path, hole_size="M3")
    short = _call(tools, "import_design", design_path=path, length=150, hole_size="M3")

    assert _supports(long, "at") == _supports(short, "at")
    assert _supports(long, "pad_at") == _supports(short, "pad_at")


def test_where_a_hole_does_not_fit_a_pad_at_the_anchor_takes_it(tools, tmp_path):
    result = _import(tools, _saved_design(tmp_path, _thin_beam()), hole_size="M6")
    assert _supports(result, "M6") == [None, None]
    assert all(room < 6.6 for room in _supports(result, "largest_hole_mm"))
    pads = [
        {
            "id": f"pad_{side}",
            "type": "cylinder",
            "diameter": "pad",
            "height": "thickness",
            "at": at,
        }
        for side, at in zip(("left", "right"), _supports(result, "pad_at"), strict=True)
    ]
    hole = {
        "id": "mounts",
        "type": "hole",
        "on": "design.top",
        "size": "M6",
        "positions": {"points": _supports(result, "pad_at")},
    }

    part = _call(
        tools,
        "create_cad_part",
        summary="a padded beam",
        spec=_part_spec(result, *pads, hole, pad=14),
    )

    assert part["success"], part
    assert part["size_mm"] == [300.0, 75.0, 8.0]  # the pads stay inside the outline


@pytest.mark.parametrize(
    "path",
    ["elsewhere.npy", "outputs/../elsewhere.npy", "outputs/design.txt"],
)
def test_only_a_design_in_outputs_is_imported(tools, tmp_path, path):
    np.save(tmp_path / "elsewhere.npy", np.ones((50, 100)))

    result = _import(tools, path)

    assert result["errors"] == [
        f"{path!r} is not a design in outputs/: give the .npy path optimize_design "
        "returned"
    ]


def test_a_design_that_cannot_be_a_part_is_refused(tools, tmp_path):
    path = _saved_design(tmp_path, np.ones((60, 60)), "photonics2d", forcedist=None)

    result = _import(tools, path)

    assert result["errors"] == [
        "photonics2d designs cannot be made into parts; these can: beams2d, "
        "thermoelastic2d"
    ]


def test_a_thermoelastic_design_keeps_its_threshold_and_its_anchors(tools, tmp_path):
    path = _saved_design(tmp_path, np.ones((64, 64)), "thermoelastic2d", forcedist=None)
    masks = (
        "fixed_elements",
        "force_elements_x",
        "force_elements_y",
        "heatsink_elements",
    )
    record = {
        "schema": 1,
        "problem_type": "thermoelastic2d",
        "conditions": {
            "volume_fraction_target": 0.3,
            **{key: {"shape": [65, 65], "nodes": []} for key in masks},
            "fixed_elements": {"shape": [65, 65], "nodes": [[0, 30], [0, 31], [0, 32]]},
            "force_elements_y": {"shape": [65, 65], "nodes": [[64, 64]]},
        },
    }
    (tmp_path / path).with_suffix(".conditions.json").write_text(json.dumps(record))

    result = _import(tools, path, hole_size="M4")

    assert result["parameters"]["threshold"]["value"] == 0.5
    assert result["body"]["threshold"] == "threshold"
    assert result["body"]["mirror"] is False
    # 300 mm across 64 pixels: the support is the left edge's middle.
    assert [(a["name"], a["at_mm"]) for a in result["anchors"]] == [
        ("support", [-150.0, 4.7]),
        ("load", [150.0, -150.0]),
    ]
    assert all(a["M4"] is not None for a in result["anchors"])
    assert result["notes"] == []


def test_a_thermoelastic_design_without_saved_conditions_says_so(tools, tmp_path):
    path = _saved_design(tmp_path, np.ones((64, 64)), "thermoelastic2d", forcedist=None)

    result = _import(tools, path)

    assert result["anchors"] == []
    assert result["notes"] == [
        "where this thermoelastic2d design is held and loaded is not known: no "
        "conditions were saved with it"
    ]


def test_an_unknown_screw_size_is_refused(tools, tmp_path):
    result = _import(tools, _saved_design(tmp_path, np.ones((50, 100))), hole_size="M7")

    assert result["errors"][0].startswith("hole_size 'M7' is not one of M2, M2.5")


def test_a_design_that_does_not_fill_its_grid_says_how_long_the_part_is(
    tools, tmp_path
):
    half = np.zeros((64, 64))
    half[:, :32] = 1  # material in the left half of the grid only
    path = _saved_design(tmp_path, half, "thermoelastic2d", forcedist=None)

    result = _import(tools, path)

    assert result["size_mm"] == [150.0, 300.0]
    assert (
        "the design's material spans 50% of its grid along x, so the part is 150 mm "
        "long; for a part 300 mm long, set length to 600"
    ) in result["notes"]
