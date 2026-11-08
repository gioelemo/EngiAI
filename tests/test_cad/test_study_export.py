"""The part log as CSV: fixed columns, one row per event, safe to open in a spreadsheet."""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import datetime

import pytest

from src.cad.spec import load_spec, spec_hash
from src.cad.store import Built, By, PartStore
from src.cad.study_export import COLUMNS, events_csv
from src.cad.templates import template_spec
from src.ui.database import DatabaseManager

pytestmark = pytest.mark.unit


def _built(length: float = 100) -> Built:
    spec = load_spec(template_spec("plate", {"length": length}))
    return Built(
        spec.model_dump(mode="json"), spec_hash(spec), "k" * 64, {"volume_mm3": 1.0}
    )


@pytest.fixture
def store():
    return PartStore(DatabaseManager(database_url="sqlite:///:memory:"))


def _rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


def test_every_event_is_a_row_under_fixed_columns(store):
    agent = By("agent", model="openai:gpt-4.1", mode="apply", message_id=12)
    user = By("user", mode="apply", client_session="tab-3")
    part, _ = store.create("chat-1", _built(), agent, summary="a plate", elapsed_ms=40)
    store.change(
        part.id,
        1,
        _built(120),
        user,
        changes=[{"op": "set", "parameter": "length", "value": 120}],
    )
    store.log("chat-1", "build_failed", agent, part_id=part.id, error=["too thin"])

    text = events_csv(store, "chat-1")
    rows = _rows(text)

    assert text.splitlines()[0] == ",".join(COLUMNS)
    assert [(r["kind"], r["actor"], r["version"]) for r in rows] == [
        ("create", "agent", "1"),
        ("edit", "user", "2"),
        ("build_failed", "agent", ""),
    ]
    created, edited, failed = rows
    assert (created["model"], created["message_id"], created["elapsed_ms"]) == (
        "openai:gpt-4.1",
        "12",
        "40",
    )
    assert (edited["client_session"], edited["base_version"], edited["diff"]) == (
        "tab-3",
        "1",
        "length: 100 → 120",
    )
    assert json.loads(edited["changes_json"]) == [
        {"op": "set", "parameter": "length", "value": 120}
    ]
    assert json.loads(failed["error"]) == ["too thin"]
    assert re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", created["timestamp_utc"]
    )
    assert datetime.fromisoformat(created["timestamp_utc"]).tzinfo is not None


def test_one_conversation_or_all_of_them(store):
    store.create("chat-1", _built(), By("agent"))
    store.create("chat-2", _built(), By("user"))

    assert [r["conversation"] for r in _rows(events_csv(store, "chat-2"))] == ["chat-2"]
    assert [r["conversation"] for r in _rows(events_csv(store))] == ["chat-1", "chat-2"]


def test_a_cell_a_spreadsheet_would_run_as_a_formula_is_quoted(store):
    part, _ = store.create(
        "chat-1", _built(), By("agent"), summary='=HYPERLINK("http://x","click")'
    )
    store.log(
        "chat-1", "export", By("user"), part_id=part.id, summary="- a dash, then text"
    )

    rows = _rows(events_csv(store, "chat-1"))

    assert rows[0]["summary"] == '\'=HYPERLINK("http://x","click")'
    assert rows[1]["summary"] == "'- a dash, then text"


def test_a_newline_in_a_summary_stays_in_its_cell(store):
    store.create("chat-1", _built(), By("agent"), summary="first line\nsecond line")

    [row] = _rows(events_csv(store, "chat-1"))

    assert row["summary"] == "first line\nsecond line"


def test_an_empty_log_is_just_the_header(store):
    assert events_csv(store, "nobody") == ",".join(COLUMNS) + "\n"
