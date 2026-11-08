"""Proposals: built like an edit, stored only once the user accepts them."""

from __future__ import annotations

import pytest

pytest.importorskip("build123d")

from src.cad.builder import build_part
from src.cad.service import (
    accept_proposal,
    propose_edit,
    propose_undo,
    reject_proposal,
)
from src.cad.store import Built, By, PartStore
from src.cad.templates import template_spec
from src.ui.database import DatabaseManager

pytestmark = pytest.mark.unit

AGENT = By("agent", model="openai:gpt-4.1", mode="propose")
USER = By("user", mode="propose", client_session="tab-1")


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # previews go to outputs/cad/ under it
    return PartStore(DatabaseManager(database_url="sqlite:///:memory:"))


@pytest.fixture
def part(store):
    created, _ = store.create(
        "chat-1", Built.of(build_part(template_spec("plate"))), AGENT
    )
    return created


def _proposal(outcome):
    assert outcome.proposal is not None, outcome
    return outcome.proposal


def _version(outcome):
    assert outcome.version is not None, outcome
    return outcome.version


def _set_length(value):
    return [{"op": "set", "parameter": "length", "value": value}]


def _length(store, part_id):
    return store.version(part_id).spec["parameters"]["length"]["value"]


def test_a_proposal_is_built_but_changes_nothing(store, part, tmp_path):
    outcome = propose_edit(store, part.id, 1, _set_length(130), AGENT, summary="longer")

    assert outcome.version is None
    assert (_proposal(outcome).status, outcome.diff) == (
        "pending",
        ["length: 100 → 130"],
    )
    assert outcome.metrics["size_mm"] == [130.0, 60.0, 5.0]
    assert store.part(part.id).current_version == 1
    # Its preview is written, so the card can show what it would look like.
    assert len(list((tmp_path / "outputs" / "cad" / part.id).glob("*.stl"))) == 1


def test_a_proposal_that_does_not_build_is_refused_and_logged(store, part):
    outcome = propose_edit(store, part.id, 1, _set_length(1), AGENT)

    assert "below its minimum 5" in outcome.errors[0]
    assert outcome.proposal is None
    assert store.events(part_id=part.id)[-1].kind == "build_failed"


def test_a_proposal_on_an_old_version_is_a_conflict(store, part):
    store.change(
        part.id, 1, Built.of(build_part(template_spec("plate", {"length": 110}))), USER
    )

    outcome = propose_edit(store, part.id, 1, _set_length(130), AGENT)

    conflict = outcome.conflict
    assert conflict is not None
    assert (conflict.base_version, conflict.current_version) == (1, 2)


def test_accepting_makes_the_agents_version_approved_by_the_user(store, part):
    proposal = _proposal(propose_edit(store, part.id, 1, _set_length(130), AGENT))

    outcome = accept_proposal(store, proposal.id, USER)

    version = _version(outcome)
    assert (version.version, version.actor, version.approved_by) == (2, "agent", "user")
    assert outcome.diff == ["length: 100 → 130"]
    assert accept_proposal(store, proposal.id, USER).closed == "accepted"


def test_a_proposal_the_part_has_moved_past_cannot_be_accepted(store, part):
    proposal = _proposal(propose_edit(store, part.id, 1, _set_length(130), AGENT))
    store.change(
        part.id, 1, Built.of(build_part(template_spec("plate", {"length": 110}))), USER
    )

    outcome = accept_proposal(store, proposal.id, USER)

    assert (outcome.version, outcome.closed) == (None, "stale")
    assert _length(store, part.id) == 110


def test_rejecting_leaves_the_part_and_closes_the_proposal(store, part):
    proposal = _proposal(propose_edit(store, part.id, 1, _set_length(130), AGENT))

    outcome = reject_proposal(store, proposal.id, USER)

    assert _proposal(outcome).status == "rejected"
    assert reject_proposal(store, proposal.id, USER).closed == "rejected"
    assert store.part(part.id).current_version == 1


def test_an_undo_can_be_proposed_too(store, part):
    store.change(
        part.id, 1, Built.of(build_part(template_spec("plate", {"length": 110}))), AGENT
    )

    outcome = propose_undo(store, part.id, 2, AGENT)

    assert outcome.diff == ["length: 110 → 100"]
    assert store.part(part.id).current_version == 2
    accepted = _version(accept_proposal(store, _proposal(outcome).id, USER))
    assert _length(store, part.id) == 100
    assert accepted.version == 3


def test_there_is_no_undo_to_propose_at_the_first_version(store, part):
    assert propose_undo(store, part.id, 1, AGENT).nothing_to_undo
