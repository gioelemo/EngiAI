"""The part card under an answer, and the record of which parts a turn changed."""

from __future__ import annotations

import contextlib
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("build123d")

with contextlib.suppress(ImportError):
    from streamlit.testing.v1 import AppTest

from src.cad.builder import build_part
from src.cad.store import Built, By, PartStore
from src.cad.templates import template_spec
from src.ui import cad_card
from src.ui.database import DatabaseManager

pytestmark = pytest.mark.unit


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A database file: AppTest may run the script on a thread of its own."""
    monkeypatch.chdir(tmp_path)
    database = DatabaseManager(database_url=f"sqlite:///{tmp_path / 'chat.db'}")
    with patch("src.ui.cad_card.get_db", return_value=database):
        yield database


@pytest.fixture
def store(db):
    return PartStore(db)


def _plate(**options):
    return Built.of(build_part(template_spec("plate", options)))


# --- What a turn changed ------------------------------------------------------------------


def test_a_turn_records_each_part_once_at_its_last_version(store):
    old, _ = store.create("chat-1", _plate(), By("agent"))
    mark = cad_card.turn_mark("chat-1")
    store.change(old.id, 1, _plate(length=120), By("agent"))
    new, _ = store.create("chat-1", _plate(width=40), By("agent"))
    store.change(old.id, 2, _plate(length=140), By("agent"))
    store.log("chat-1", "export", By("agent"), part_id=new.id, version=1)

    parts, events = cad_card.turn_parts("chat-1", mark)

    assert parts == [
        {"part_id": old.id, "version": 3},
        {"part_id": new.id, "version": 1},
    ]
    assert len(events) == 4


def test_the_agents_events_are_linked_to_the_answer(store):
    part, _ = store.create("chat-1", _plate(), By("agent"))
    mark = 0
    store.change(part.id, 1, _plate(length=120), By("user"))

    _, events = cad_card.turn_parts("chat-1", mark)
    cad_card.attach_turn_events(events, message_id=12, client_session="tab-9")

    linked = [(e.actor, e.message_id, e.client_session) for e in store.events()]
    assert linked == [("agent", 12, "tab-9"), ("user", None, None)]


def test_without_a_conversation_a_turn_records_nothing():
    assert cad_card.turn_mark(None) is None
    assert cad_card.turn_parts("chat-1", None) == ([], [])


# --- The card -------------------------------------------------------------------------------


def _cards():
    import streamlit as st

    from src.ui.cad_card import render_cad_cards

    for setting, default in {
        "stl_color": "#0069B4",
        "stl_material": "material",
        "stl_auto_rotate": False,
        "stl_height": 300,
        "stl_opacity": 1.0,
        "stl_shininess": 30,
    }.items():
        st.session_state.setdefault(setting, default)
    render_cad_cards(st.session_state["refs"], 0)


def _render(refs):
    app = AppTest.from_function(_cards, default_timeout=60)
    app.session_state["refs"] = refs
    return app.run()


def test_a_card_shows_the_part_its_size_and_its_downloads(store):
    part, _ = store.create("chat-1", _plate(), By("agent"))

    app = _render([{"part_id": part.id, "version": 1}])

    assert not app.exception
    card = app.card[0]
    assert (card.label, card.icon) == ("Plate · v1", ":material/view_in_ar:")
    assert card.caption_text == (
        "By the agent · 100 × 60 × 5 mm · 30.0 cm³ · 37 g of PLA"  # noqa: RUF001
    )
    assert app.expander[0].label == "Dimensions"
    assert "| Length | 100 mm |" in app.expander[0].markdown[0].value
    labels = [button.proto.label for button in app.get("download_button")]
    assert labels == ["STEP", "STL"]


def test_an_older_answer_shows_its_own_version_and_what_is_current(store):
    part, _ = store.create("chat-1", _plate(), By("agent"))
    store.change(part.id, 1, _plate(length=120), By("user"))

    app = _render([{"part_id": part.id, "version": 1}])

    assert app.card[0].caption_text.endswith("· now at v2")
    assert "| Length | 100 mm |" in app.expander[0].markdown[0].value


def test_a_part_made_from_an_optimized_design_says_which(store):
    design = store.add_design(
        "chat-1",
        np.ones((10, 20)),
        "beams2d",
        source_path="outputs/beams2d_design_optimized_20261109_120000_000_0.npy",
    )
    body = {
        "id": "design",
        "type": "design",
        "design": design,
        "length": 80,
        "thickness": 5,
        "mirror": True,
    }
    spec = {"schema_version": 1, "name": "Beam", "features": [body]}
    part, _ = store.create("chat-1", Built.of(build_part(spec, store)), By("agent"))

    app = _render([{"part_id": part.id, "version": 1}])

    assert not app.exception
    assert app.card[0].caption[0].value == (
        "From beams2d_design_optimized_20261109_120000_000_0.npy, mirrored"
    )


@pytest.mark.usefixtures("db")
def test_a_card_for_a_deleted_part_says_so():
    app = _render([{"part_id": "0" * 32, "version": 1}])

    assert not app.exception
    assert app.caption[0].value == "This part has been deleted."


# --- The live card ---------------------------------------------------------------------------


def _chat():
    import streamlit as st

    from src.ui.cad_card import render_cad_cards

    for setting, default in {
        "stl_color": "#0069B4",
        "stl_material": "material",
        "stl_auto_rotate": False,
        "stl_height": 300,
        "stl_opacity": 1.0,
        "stl_shininess": 30,
    }.items():
        st.session_state.setdefault(setting, default)
    for index, message in enumerate(st.session_state["messages"]):
        render_cad_cards(message.get("cad"), index)


def _answer(part_id, version):
    return {
        "role": "assistant",
        "content": "x",
        "cad": [{"part_id": part_id, "version": version}],
    }


def _open(*messages):
    app = AppTest.from_function(_chat, default_timeout=60)
    app.session_state["messages"] = list(messages)
    app.session_state["session_id"] = "tab-3"
    return app.run()


def _length(store, part_id):
    return store.version(part_id).spec["parameters"]["length"]["value"]


def test_only_the_latest_answer_that_shows_a_part_gets_its_live_card(store):
    part, _ = store.create("chat-1", _plate(), By("agent"))
    store.change(part.id, 1, _plate(length=120), By("agent"))

    app = _open(_answer(part.id, 1), _answer(part.id, 2))

    assert not app.exception
    assert [card.label for card in app.card] == ["Plate · v1", "Plate · v2"]
    # The live card is the raised one.
    assert [card.elevated for card in app.card] == [False, True]
    assert app.card[0].caption_text.endswith("· now at v2")
    assert [b.label for b in app.button if b.label == "Apply"] == ["Apply"]


def test_the_view_controls_are_in_the_card_header(store):
    part, _ = store.create("chat-1", _plate(), By("agent"))

    app = _open(_answer(part.id, 1))

    assert not app.exception
    assert len(app.card[0].header_extras.get("popover")) == 1


def test_applying_a_dimension_stores_the_users_version(store):
    part, _ = store.create("chat-1", _plate(), By("agent"))
    app = _open(_answer(part.id, 1))

    app.number_input(key=f"cad_part_{part.id}_length").set_value(120.0)
    app.button(key=f"cad_part_{part.id}_apply").click().run()

    assert not app.exception
    version = store.version(part.id)
    assert (version.version, version.actor, _length(store, part.id)) == (2, "user", 120)
    event = store.events(part_id=part.id)[-1]
    assert (event.kind, event.actor, event.client_session, event.diff) == (
        "edit",
        "user",
        "tab-3",
        ["length: 100 → 120"],
    )
    assert app.card[0].label == "Plate · v2"
    assert app.card[0].caption_text.startswith("By you")
    assert app.number_input(key=f"cad_part_{part.id}_length").value == 120.0


def test_a_change_that_builds_with_warnings_shows_them(store):
    tab = {
        "id": "tab",
        "type": "box",
        "at": [55, 0],
        "length": 10,
        "width": 10,
        "height": 5,
    }
    spec = {
        "schema_version": 1,
        "name": "Plate",
        "parameters": {"length": {"value": 100}},
        "features": [
            {
                "id": "plate",
                "type": "box",
                "length": "length",
                "width": 60,
                "height": 5,
            },
            tab,
        ],
    }
    part, _ = store.create("chat-1", Built.of(build_part(spec)), By("agent"))
    app = _open(_answer(part.id, 1))

    # 130 mm long, the plate swallows the tab that stood off its end.
    app.number_input(key=f"cad_part_{part.id}_length").set_value(130.0)
    app.button(key=f"cad_part_{part.id}_apply").click().run()

    assert not app.exception
    assert store.version(part.id).version == 2
    assert [w.value for w in app.warning] == [
        "features[1] (box 'tab'): adds nothing at these dimensions, as it lies "
        "inside the part"
    ]


def test_a_failed_change_says_why_and_keeps_what_was_typed(store):
    built = Built.of(build_part(template_spec("mounting_plate")))
    part, _ = store.create("chat-1", built, By("agent"))
    app = _open(_answer(part.id, 1))

    app.number_input(key=f"cad_part_{part.id}_thickness").set_value(6.0)
    app.button(key=f"cad_part_{part.id}_apply").click().run()

    assert not app.exception
    assert "goes through the part" in app.error[0].value
    assert store.part(part.id).current_version == 1
    assert app.number_input(key=f"cad_part_{part.id}_thickness").value == 6.0
    event = store.events(part_id=part.id)[-1]
    assert (event.kind, event.actor) == ("build_failed", "user")


def test_applying_nothing_says_so(store):
    part, _ = store.create("chat-1", _plate(), By("agent"))
    app = _open(_answer(part.id, 1))

    app.button(key=f"cad_part_{part.id}_apply").click().run()

    assert app.info[0].value == "No dimension has changed."
    assert store.part(part.id).current_version == 1


def test_the_agents_edit_is_named_beside_its_undo(store):
    part, _ = store.create("chat-1", _plate(), By("agent"))
    store.change(part.id, 1, _plate(length=120), By("agent"))
    app = _open(_answer(part.id, 2))

    assert ":material/smart_toy: The agent changed length: 100 → 120" in [
        m.value for m in app.markdown
    ]
    app.button(key=f"cad_part_{part.id}_undo").click().run()

    assert not app.exception
    version = store.version(part.id)
    assert (version.version, version.actor, version.origin) == (3, "user", "undo")
    assert _length(store, part.id) == 100
    assert not [m for m in app.markdown if "The agent changed" in m.value]


def test_history_restores_an_earlier_version(store):
    part, _ = store.create("chat-1", _plate(), By("agent"))
    store.change(part.id, 1, _plate(length=120), By("user"))
    store.change(part.id, 2, _plate(length=140), By("user"))
    app = _open(_answer(part.id, 1))

    app.toggle(key=f"cad_part_{part.id}_history").set_value(True).run()
    rows = [c.value for c in app.caption if c.value.startswith("**v")]
    app.button(key=f"cad_part_{part.id}_restore_1").click().run()

    assert rows[0].startswith("**v3** · you · just now · length: 120 → 140")
    assert rows[-1].startswith("**v1** · the agent · just now · created")
    version = store.version(part.id)
    assert (version.version, version.origin, version.restores_version) == (
        4,
        "restore",
        1,
    )
    assert _length(store, part.id) == 100


# --- What the agent is told ---------------------------------------------------------------


def test_the_agent_is_told_each_user_change_once(store):
    part, _ = store.create("chat-1", _plate(), By("agent"))
    store.change(part.id, 1, _plate(length=120), By("user"))
    store.change(part.id, 2, _plate(length=120, width=40), By("agent"))
    store.change(part.id, 3, _plate(length=150, width=40), By("user"))

    note = cad_card.user_changes_note("chat-1")

    assert note == (
        "[CAD update, not typed by the user] Since your last turn the user changed "
        "'Plate' v1 → v4: length: 100 → 120; length: 120 → 150. "
        "Call get_cad_part before editing."
    )
    assert cad_card.user_changes_note("chat-1") is None


def test_with_no_user_change_there_is_no_note(store):
    store.create("chat-1", _plate(), By("agent"))

    assert cad_card.user_changes_note("chat-1") is None
    assert cad_card.user_changes_note(None) is None


# --- "Ask me first" ------------------------------------------------------------------------


def _proposed(store, part_id, length=130):
    from src.cad.service import propose_edit

    changes = [{"op": "set", "parameter": "length", "value": length}]
    proposal = propose_edit(
        store, part_id, 1, changes, By("agent", mode="propose")
    ).proposal
    assert proposal is not None
    return proposal


def test_a_proposal_shows_what_would_change_and_waits(store):
    part, _ = store.create("chat-1", _plate(), By("agent"))
    _proposed(store, part.id)

    app = _open(_answer(part.id, 1))

    assert not app.exception
    assert ":material/pending: **The agent proposes:** length: 100 → 130" in [
        m.value for m in app.markdown
    ]
    assert any(
        c.value.startswith("It would be 130 × 60 × 5 mm")  # noqa: RUF001
        and c.value.endswith("Nothing changes until you accept it.")
        for c in app.caption
    )
    assert store.part(part.id).current_version == 1


def test_accepting_makes_the_agents_version_with_the_users_approval(store):
    part, _ = store.create("chat-1", _plate(), By("agent"))
    _proposed(store, part.id)
    app = _open(_answer(part.id, 1))

    app.button(key=f"cad_part_{part.id}_accept").click().run()

    assert not app.exception
    version = store.version(part.id)
    assert (version.version, version.actor, version.approved_by) == (2, "agent", "user")
    assert app.card[0].caption_text.startswith("By the agent, accepted by you")
    assert not [m for m in app.markdown if "The agent proposes" in m.value]


def test_rejecting_leaves_the_part_as_it_was(store):
    part, _ = store.create("chat-1", _plate(), By("agent"))
    proposal = _proposed(store, part.id)
    app = _open(_answer(part.id, 1))

    app.button(key=f"cad_part_{part.id}_reject").click().run()

    assert store.proposal(proposal.id).status == "rejected"
    assert store.part(part.id).current_version == 1
    assert not [m for m in app.markdown if "The agent proposes" in m.value]


def test_editing_the_part_sets_a_pending_proposal_aside_and_says_so(store):
    part, _ = store.create("chat-1", _plate(), By("agent"))
    proposal = _proposed(store, part.id)
    app = _open(_answer(part.id, 1))

    app.number_input(key=f"cad_part_{part.id}_width").set_value(40.0)
    app.button(key=f"cad_part_{part.id}_apply").click().run()

    assert store.proposal(proposal.id).status == "stale"
    assert app.info[0].value.startswith(
        "The agent's pending proposal was for the version"
    )


def test_the_agent_is_told_how_its_proposals_went(store):
    part, _ = store.create("chat-1", _plate(), By("agent"))
    from src.cad.service import accept_proposal, reject_proposal

    accept_proposal(store, _proposed(store, part.id).id, By("user"))
    rejected = store.propose(part.id, 2, _plate(length=160), By("agent"))
    reject_proposal(store, rejected.id, By("user"))

    assert cad_card.user_changes_note("chat-1") == (
        "[CAD update, not typed by the user] Since your last turn the user changed "
        "'Plate' v1 → v2: accepted your proposal (length: 100 → 130); rejected your "
        "proposal. Call get_cad_part before editing."
    )


def test_only_a_chat_with_part_events_offers_its_cad_log(store):
    store.create("chat-1", _plate(), By("agent"))

    assert cad_card.cad_log_exists("chat-1")
    assert not cad_card.cad_log_exists("chat-2")
    assert cad_card.cad_log_csv("chat-1").splitlines()[1].split(",")[4] == "create"
