"""Grouping and searching the sidebar's chat list.

A chat's title is the first words of its first message, so titles repeat: one
real deployment listed "Slice and print STL file" six times. The list is
therefore grouped by when each chat was started and can be searched. These
tests pin the grouping and filtering (``group_chats``) and the time conversion
that keeps the day groups right (``_utc_to_local``).
"""

from __future__ import annotations

import datetime
import time
from typing import Any

import pytest

from src.ui.chat_management import _utc_to_local, group_chats

_NOW = datetime.datetime(2026, 10, 26, 20, 0)


def _chat(title: str, *, days_ago: float, pinned: bool = False) -> tuple[str, dict]:
    created = _NOW - datetime.timedelta(days=days_ago)
    return f"{title}@{days_ago}", {
        "title": title,
        "created_at": created,
        "pinned": pinned,
    }


def _shape(groups: list[tuple[str, list[Any]]]) -> list[tuple[str, list[str]]]:
    return [(label, [item[0] for item in items]) for label, items in groups]


@pytest.mark.unit
def test_groups_run_pinned_then_newest_first() -> None:
    chats = [
        _chat("Old", days_ago=70),
        _chat("Beam", days_ago=3, pinned=True),
        _chat("Slice and print STL file", days_ago=1),
        _chat("Slice and print STL file", days_ago=0.1),
        _chat("Definition of a beam", days_ago=12),
        _chat("Week", days_ago=5),
    ]

    assert _shape(group_chats(chats, "", _NOW)) == [
        ("Pinned", ["Beam@3"]),
        ("Today", ["Slice and print STL file@0.1"]),
        ("Yesterday", ["Slice and print STL file@1"]),
        ("Previous 7 days", ["Week@5"]),
        ("Previous 30 days", ["Definition of a beam@12"]),
        ("August 2026", ["Old@70"]),
    ]


@pytest.mark.unit
def test_days_are_calendar_days_not_24_hour_spans() -> None:
    """Started at 23:50 yesterday is "Yesterday", even ten minutes later."""
    now = datetime.datetime(2026, 10, 27, 0, 0)
    late = (
        "late",
        {"title": "late", "created_at": datetime.datetime(2026, 10, 26, 23, 50)},
    )

    assert _shape(group_chats([late], "", now)) == [("Yesterday", ["late"])]


@pytest.mark.unit
def test_newest_first_within_a_group() -> None:
    chats = [_chat("a", days_ago=20), _chat("b", days_ago=9), _chat("c", days_ago=15)]

    [(label, items)] = _shape(group_chats(chats, "", _NOW))

    assert label == "Previous 30 days"
    assert items == ["b@9", "c@15", "a@20"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("stl", ["Slice and print STL file@0.1", "Slice STL with config@40"]),
        ("SLICE config", ["Slice STL with config@40"]),  # every word, any case
        # A blank query keeps everything, newest first.
        ("  ", ["Slice and print STL file@0.1", "Beam@2", "Slice STL with config@40"]),
        ("nothing like this", []),
    ],
)
def test_search_keeps_chats_whose_title_has_every_word(
    query: str, expected: list[str]
) -> None:
    chats = [
        _chat("Slice and print STL file", days_ago=0.1),
        _chat("Slice STL with config", days_ago=40),
        _chat("Beam", days_ago=2),
    ]

    found = [
        chat_id
        for _, items in _shape(group_chats(chats, query, _NOW))
        for chat_id in items
    ]

    assert found == expected


@pytest.mark.unit
def test_a_chat_without_a_start_time_counts_as_new() -> None:
    chat = ("fresh", {"title": "fresh", "created_at": None})

    assert _shape(group_chats([chat], "", _NOW)) == [("Today", ["fresh"])]


@pytest.mark.unit
def test_database_utc_becomes_local_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """23:30 UTC is already the next day in Zurich, which is the case that matters.

    The database stores naive UTC while chats made this session use local time;
    without the conversion a chat started just after local midnight lands in
    "Yesterday".
    """
    monkeypatch.setenv("TZ", "Europe/Zurich")
    time.tzset()
    try:
        local = _utc_to_local(datetime.datetime(2026, 10, 26, 23, 30))
    finally:
        monkeypatch.undo()
        time.tzset()

    assert local == datetime.datetime(2026, 10, 27, 0, 30)
    assert _utc_to_local(None) is None
