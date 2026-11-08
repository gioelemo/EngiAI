"""Thumbs up/down on answers: the widget under each answer, and the totals.

The widget is driven through Streamlit's AppTest; the totals are a pure
function. The database side (columns, set and list) is in test_database.py.
"""

from __future__ import annotations

import contextlib
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.ui.answer_ratings import DIRECT, UNKNOWN, answer_agents, summarize_ratings
from src.ui.chat_management import _to_display_message

with contextlib.suppress(ImportError):
    from streamlit.testing.v1 import AppTest


def _answer(**extra: Any) -> dict[str, Any]:
    return {"role": "assistant", "content": "Here is your beam.", **extra}


def _render(message: dict[str, Any]) -> Any:
    # Unannotated: AppTest runs this function's source alone, without imports.
    def script(message):
        from src.ui.message_processing import display_message

        display_message(message, 0)

    return AppTest.from_function(script, args=(message,), default_timeout=60)


@pytest.mark.unit
def test_an_answer_with_a_model_gets_thumbs_keyed_to_its_row():
    """Keyed by row id: a positional key would carry one chat's rating to another."""
    app = _render(_answer(id=42, model="openai:gpt-4.1")).run()

    assert not app.exception
    [thumbs] = app.feedback
    assert thumbs.key == "feedback_42"
    assert thumbs.value is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "message",
    [
        _answer(model="openai:gpt-4.1"),  # never saved: nothing to save against
        _answer(id=42),  # no model: canned replies, answers from before ratings
        {"role": "user", "content": "Optimize a beam", "id": 41, "model": "m"},
    ],
)
def test_only_saved_model_answers_can_be_rated(message):
    app = _render(message).run()

    assert not app.exception
    assert not app.feedback


@pytest.mark.unit
def test_a_stored_rating_shows_and_a_change_is_saved():
    db = MagicMock()
    with patch("src.ui.message_processing.get_db", return_value=db):
        app = _render(_answer(id=42, model="openai:gpt-4.1", feedback=1)).run()
        assert app.feedback[0].value == 1

        app.feedback[0].set_value(0).run()

    db.set_message_feedback.assert_called_once_with(42, 0)


@pytest.mark.unit
def test_display_messages_keep_the_rating_fields_from_the_database():
    stored = {
        "id": 7,
        "role": "assistant",
        "content": "x",
        "feedback": 0,
        "model": "ollama:qwen3:4b",
        "activity": None,
    }

    shown = _to_display_message({**stored, "charts": [{"kind": "convergence"}]})

    assert (shown["id"], shown["feedback"], shown["model"]) == (7, 0, "ollama:qwen3:4b")
    assert shown["charts"] == [{"kind": "convergence"}]
    assert "feedback" not in _to_display_message({**stored, "feedback": None})


@pytest.mark.unit
def test_answer_agents_reads_the_record():
    assert answer_agents({"agents": ["HPC agent", "Search agent"]}) == [
        "HPC agent",
        "Search agent",
    ]
    assert answer_agents({"agents": []}) == [DIRECT], "no route: supervisor answered"
    assert answer_agents(None) == [UNKNOWN]


@pytest.mark.unit
def test_totals_by_model_and_by_agent_most_rated_first():
    """An answer that used two agents counts once for each of them."""

    def rated(feedback: int, model: str, *agents: str) -> dict[str, Any]:
        return {
            "feedback": feedback,
            "model": model,
            "activity": {"agents": list(agents)},
        }

    # Pinned: the real labels come from LLM_MODEL_LABELS, which .env can set.
    with patch(
        "src.ui.answer_ratings.model_option_label",
        side_effect=lambda model: model.split(":", 1)[1],
    ):
        by_model, by_agent = summarize_ratings(
            [
                rated(1, "openai:gpt-4.1", "Engineering agent"),
                rated(1, "openai:gpt-4.1", "Engineering agent", "Whiteboard agent"),
                rated(0, "openai:gpt-4.1", "HPC agent"),
                rated(0, "ollama:qwen3:4b"),
            ]
        )

    assert [(r["Model"], r["👍"], r["👎"]) for r in by_model] == [
        ("gpt-4.1", 2, 1),
        ("qwen3:4b", 0, 1),
    ]
    assert by_model[0]["Positive"] == pytest.approx(2 / 3)
    assert [(r["Agent"], r["👍"], r["👎"]) for r in by_agent] == [
        ("Engineering agent", 2, 0),
        ("HPC agent", 0, 1),
        (DIRECT, 0, 1),
        ("Whiteboard agent", 1, 0),
    ]


@pytest.mark.unit
def test_the_settings_section_shows_a_hint_until_something_is_rated():
    def script(rated):
        from src.ui.answer_ratings import render_answer_ratings

        render_answer_ratings(rated)

    empty = AppTest.from_function(script, args=([],), default_timeout=60).run()
    assert "No answers rated yet" in empty.info[0].value
    assert not empty.dataframe

    one = [{"feedback": 1, "model": "openai:gpt-4.1", "activity": {"agents": []}}]
    filled = AppTest.from_function(script, args=(one,), default_timeout=60).run()
    assert not filled.exception
    assert len(filled.dataframe) == 2
    assert filled.caption[0].value == "1 rated answer"


@pytest.mark.unit
def test_a_reopened_answer_keeps_every_column_added_to_messages():
    """A column the reload drops shows nothing once the chat is reopened.

    That happened to the part cards (``cad``): stored with the answer, drawn in
    the session that made them, and gone after a reload.
    """
    from src.ui.database import _ADDED_MESSAGE_COLUMNS

    stored = {"id": 7, "role": "assistant", "content": "x"}
    values = {column: [{"from": column}] for column in _ADDED_MESSAGE_COLUMNS}

    shown = _to_display_message({**stored, **values})

    assert {column: shown.get(column) for column in values} == values
