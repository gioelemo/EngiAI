"""The CAD agent's tools: what they store, what they refuse, and what they tell the model."""

from __future__ import annotations

import json
from dataclasses import dataclass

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
