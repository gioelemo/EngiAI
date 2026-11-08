"""The part card under an answer, and the record of which parts a turn changed."""

from __future__ import annotations

import contextlib
from unittest.mock import patch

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
    assert app.markdown[0].value == "**Plate** · v1"
    assert app.caption[0].value == (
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

    assert app.caption[0].value.endswith("· now at v2")
    assert "| Length | 100 mm |" in app.expander[0].markdown[0].value


@pytest.mark.usefixtures("db")
def test_a_card_for_a_deleted_part_says_so():
    app = _render([{"part_id": "0" * 32, "version": 1}])

    assert not app.exception
    assert app.caption[0].value == "This part has been deleted."
