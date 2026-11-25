"""The part store: versions that never change, edits that cannot overwrite, a full log."""

from __future__ import annotations

import dataclasses
import sqlite3
import threading

import pytest
from sqlalchemy import text

from src.cad.spec import load_spec, spec_hash
from src.cad.store import (
    Built,
    By,
    NothingToUndo,
    PartStore,
    ProposalClosed,
    VersionConflict,
)
from src.cad.templates import template_spec
from src.ui.database import DatabaseManager

pytestmark = pytest.mark.unit

USER = By("user", mode="apply", client_session="tab-1")
AGENT = By("agent", model="openai:gpt-4.1", mode="apply", message_id=7)


def _built(length: float = 100, name: str = "Plate") -> Built:
    spec = load_spec({**template_spec("plate", {"length": length}), "name": name})
    return Built(
        spec.model_dump(mode="json"),
        spec_hash(spec),
        f"{int(length):064d}",
        {"volume_mm3": length * 300},
    )


def _length(version) -> float:
    return version.spec["parameters"]["length"]["value"]


@pytest.fixture
def db():
    return DatabaseManager(database_url="sqlite:///:memory:")


@pytest.fixture
def store(db):
    return PartStore(db)


@pytest.fixture
def part(store):
    created, _ = store.create("chat-1", _built(100), AGENT, summary="a plate")
    return created


# --- Versions -------------------------------------------------------------------------------


def test_a_new_part_starts_at_v1_and_logs_who_made_it(store, part):
    version = store.version(part.id)

    assert (part.current_version, part.created_by, part.name) == (1, "agent", "Plate")
    assert (version.version, version.origin, version.actor) == (1, "create", "agent")
    [event] = store.events(part_id=part.id)
    assert (event.kind, event.actor, event.model, event.message_id, event.summary) == (
        "create",
        "agent",
        "openai:gpt-4.1",
        7,
        "a plate",
    )


def test_an_edit_adds_a_version_and_records_what_changed(store, part):
    version = store.change(
        part.id,
        1,
        _built(120, name="Long plate"),
        USER,
        changes=[{"op": "set", "parameter": "length", "value": 120}],
        elapsed_ms=40,
    )

    assert (version.version, version.parent_version, version.actor) == (2, 1, "user")
    assert store.part(part.id).name == "Long plate"
    event = store.events(part_id=part.id)[-1]
    assert event.diff == ["name: 'Plate' → 'Long plate'", "length: 100 → 120"]
    assert (event.base_version, event.version, event.changes[0]["value"]) == (1, 2, 120)
    assert (event.mode, event.client_session, event.elapsed_ms) == (
        "apply",
        "tab-1",
        40,
    )


def test_an_edit_of_an_old_version_is_refused_and_writes_nothing(store, part):
    store.change(part.id, 1, _built(120), USER)

    with pytest.raises(VersionConflict) as conflict:
        store.change(part.id, 1, _built(140), AGENT)

    assert (conflict.value.base_version, conflict.value.current_version) == (1, 2)
    assert [v.version for v in store.versions(part.id)] == [1, 2]
    assert _length(store.version(part.id)) == 120


def test_two_writers_from_the_same_version_cannot_both_win(tmp_path):
    """The compare-and-swap, with two threads and a real database file."""
    store = PartStore(
        DatabaseManager(database_url=f"sqlite:///{tmp_path / 'parts.db'}")
    )
    part, _ = store.create("chat-1", _built(100), AGENT)
    start = threading.Barrier(2)
    outcomes: list[str] = []

    def write(length):
        start.wait()
        try:
            store.change(part.id, 1, _built(length), USER)
            outcomes.append("won")
        except VersionConflict:
            outcomes.append("conflict")

    threads = [threading.Thread(target=write, args=(n,)) for n in (110, 120)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(outcomes) == ["conflict", "won"]
    assert [v.version for v in store.versions(part.id)] == [1, 2]


def test_views_are_read_only(part):
    with pytest.raises(dataclasses.FrozenInstanceError):
        part.current_version = 5


# --- Undo and restore ------------------------------------------------------------------------


def test_undo_walks_back_through_the_changes_instead_of_redoing(store, part):
    store.change(part.id, 1, _built(120), USER)
    store.change(part.id, 2, _built(140), AGENT)

    first = store.undo(part.id, 3, USER)
    second = store.undo(part.id, 4, USER)

    assert (_length(first), first.origin, first.restores_version) == (120, "undo", 2)
    assert (_length(second), second.restores_version) == (100, 1)
    assert not store.can_undo(part.id)
    with pytest.raises(NothingToUndo):
        store.undo(part.id, 5, USER)


def test_undo_after_a_new_edit_undoes_that_edit(store, part):
    store.change(part.id, 1, _built(120), USER)
    store.undo(part.id, 2, USER)  # v3: back to 100
    store.change(part.id, 3, _built(160), AGENT)  # v4

    assert _length(store.undo(part.id, 4, USER)) == 100


def test_restore_copies_an_old_version_and_can_itself_be_undone(store, part):
    store.change(part.id, 1, _built(120), USER)
    store.change(part.id, 2, _built(140), USER)

    restored = store.restore(part.id, 3, 1, USER)
    undone = store.undo(part.id, 4, USER)

    assert (_length(restored), restored.origin, restored.restores_version) == (
        100,
        "restore",
        1,
    )
    assert _length(undone) == 140
    assert store.events(part_id=part.id)[-1].diff == ["length: 100 → 140"]


def test_undo_must_also_start_from_the_current_version(store, part):
    store.change(part.id, 1, _built(120), AGENT)

    with pytest.raises(VersionConflict):
        store.undo(part.id, 1, USER)


def test_an_undo_row_that_names_no_version_is_reported(store, db, part):
    """Every undo the store writes names what it restores; a damaged row says so."""
    store.change(part.id, 1, _built(120), USER)
    store.undo(part.id, 2, USER)  # v3, restoring v1
    with db.engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE cad_part_versions SET restores_version = NULL WHERE version = 3"
            )
        )

    with pytest.raises(LookupError, match="v3 is an undo with no version to restore"):
        store.undo_target(part.id)


# --- Proposals ------------------------------------------------------------------------------


def _propose(store, part, length, base=1):
    by = By("agent", model="google_genai:gemini-3-flash-preview", mode="propose")
    return store.propose(part.id, base, _built(length), by, summary=f"length {length}")


def test_a_proposal_changes_nothing_until_accepted(store, part):
    proposal = _propose(store, part, 130)

    assert (proposal.status, proposal.diff) == ("pending", ["length: 100 → 130"])
    assert store.part(part.id).current_version == 1
    assert store.pending_proposal(part.id) == proposal


def test_accepting_writes_the_agents_spec_approved_by_the_user(store, part):
    proposal = _propose(store, part, 130)

    version = store.accept(proposal.id, By("user", mode="propose"))

    assert (version.version, version.origin, version.actor, version.approved_by) == (
        2,
        "accept",
        "agent",
        "user",
    )
    assert _length(version) == 130
    event = store.events(part_id=part.id)[-1]
    assert (event.kind, event.actor, event.model, event.proposal_id) == (
        "accept",
        "user",
        "google_genai:gemini-3-flash-preview",
        proposal.id,
    )
    assert store.proposal(proposal.id).status == "accepted"
    assert store.pending_proposal(part.id) is None


def test_a_newer_proposal_supersedes_the_pending_one(store, part):
    first = _propose(store, part, 130)
    second = _propose(store, part, 150)

    assert store.proposal(first.id).status == "superseded"
    assert store.pending_proposal(part.id).id == second.id
    with pytest.raises(ProposalClosed, match="superseded"):
        store.accept(first.id, USER)


def test_a_user_edit_makes_a_pending_proposal_stale(store, part):
    proposal = _propose(store, part, 130)

    store.change(part.id, 1, _built(110), USER)

    assert store.proposal(proposal.id).status == "stale"
    with pytest.raises(ProposalClosed, match="stale"):
        store.accept(proposal.id, USER)
    kinds = [e.kind for e in store.events(part_id=part.id)]
    assert kinds == ["create", "propose", "edit", "stale"]


def test_rejecting_closes_the_proposal_and_leaves_the_part(store, part):
    proposal = _propose(store, part, 130)

    rejected = store.reject(proposal.id, USER)

    assert (rejected.status, rejected.resolved_by) == ("rejected", "user")
    assert store.part(part.id).current_version == 1


def test_a_proposal_on_an_old_version_is_refused(store, part):
    store.change(part.id, 1, _built(110), USER)

    with pytest.raises(VersionConflict):
        _propose(store, part, 130, base=1)


# --- The log and the agent's view ----------------------------------------------------------


def test_a_failed_build_is_logged_without_a_part(store):
    event_id = store.log(
        "chat-2", "build_failed", AGENT, error=["features[1]: does not touch the part"]
    )

    [event] = store.events(conversation_id="chat-2")
    assert (event.id, event.part_id, event.kind) == (event_id, None, "build_failed")
    assert event.error == ["features[1]: does not touch the part"]


def test_the_agent_hears_only_about_user_changes_since_it_last_looked(store, part):
    store.change(part.id, 1, _built(120), USER)
    store.change(part.id, 2, _built(130), AGENT)
    store.change(part.id, 3, _built(140), USER)

    news = store.unsynced_user_changes(part.id)
    store.mark_agent_synced(part.id, news[-1].id)

    assert [(e.version, e.diff) for e in news] == [
        (2, ["length: 100 → 120"]),
        (4, ["length: 130 → 140"]),
    ]
    assert store.unsynced_user_changes(part.id) == []


def test_parts_are_listed_per_conversation(store, part):
    other, _ = store.create("chat-2", _built(80), USER)

    assert [p.id for p in store.parts("chat-1")] == [part.id]
    assert [p.id for p in store.parts("chat-2")] == [other.id]


# --- Deleting a conversation ---------------------------------------------------------------


def test_deleting_a_conversation_removes_its_parts_and_their_files(
    db, store, part, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    kept, _ = store.create("chat-2", _built(80), USER)
    _propose(store, part, 130)
    for part_id in (part.id, kept.id):
        folder = tmp_path / "outputs" / "cad" / part_id
        folder.mkdir(parents=True)
        (folder / "mesh.stl").write_text("solid")

    db.delete_conversation("chat-1")

    assert store.part(part.id) is None
    assert store.versions(part.id) == []
    assert store.events(conversation_id="chat-1") == []
    assert store.pending_proposal(part.id) is None
    assert not (tmp_path / "outputs" / "cad" / part.id).exists()
    assert store.part(kept.id) is not None
    assert (tmp_path / "outputs" / "cad" / kept.id / "mesh.stl").exists()


def test_a_database_from_before_parts_gets_their_tables(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE conversations (id VARCHAR PRIMARY KEY, name VARCHAR)"
        )

    store = PartStore(DatabaseManager(database_url=f"sqlite:///{path}"))
    part, _ = store.create("chat-1", _built(100), USER)

    reopened = store.part(part.id)
    assert reopened is not None
    assert reopened.current_version == 1
