"""The thumbs-up/down totals on the Settings page, by model and by agent.

Each rated answer stores its rating, the model that wrote it, and its activity
record, whose ``agents`` lists the agents the supervisor routed to. Only
answers that recorded their model can be rated (see ``_render_feedback`` in
``message_processing``), so every rated answer has both.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import streamlit as st

from src.ui.chat_management import model_option_label

DIRECT = "Supervisor (direct answer)"
UNKNOWN = "Unknown"


def answer_agents(activity: dict[str, Any] | None) -> list[str]:
    """The agents behind an answer; none routed to means the supervisor answered."""
    if not activity:
        return [UNKNOWN]
    return list(activity.get("agents") or []) or [DIRECT]


def summarize_ratings(
    rated: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rows of thumbs up/down per model and per agent, most rated first.

    An answer that involved two agents counts once for each of them.
    """
    by_model: dict[str, Counter[int]] = {}
    by_agent: dict[str, Counter[int]] = {}
    for answer in rated:
        rating = answer["feedback"]
        model = answer.get("model")
        label = model_option_label(model) if model else UNKNOWN
        by_model.setdefault(label, Counter())[rating] += 1
        for agent in answer_agents(answer.get("activity")):
            by_agent.setdefault(agent, Counter())[rating] += 1
    return _rows(by_model, "Model"), _rows(by_agent, "Agent")


def _rows(counts: dict[str, Counter[int]], name: str) -> list[dict[str, Any]]:
    rows = [
        {
            name: key,
            "👍": tally[1],
            "👎": tally[0],
            "Positive": tally[1] / (tally[0] + tally[1]),
        }
        for key, tally in counts.items()
    ]
    return sorted(rows, key=lambda row: (-(row["👍"] + row["👎"]), row[name]))


def render_answer_ratings(rated: list[dict[str, Any]]) -> None:
    """The totals as two tables, or a hint when nothing has been rated yet."""
    if not rated:
        st.info(
            "No answers rated yet. Use 👍 or 👎 under any answer in the chat; "
            "the totals appear here."
        )
        return
    st.caption(f"{len(rated)} rated answer{'' if len(rated) == 1 else 's'}")
    by_model, by_agent = summarize_ratings(rated)
    positive = st.column_config.ProgressColumn(
        "Positive", format="percent", min_value=0.0, max_value=1.0
    )
    left, right = st.columns(2, gap="medium")
    with left:
        st.dataframe(by_model, hide_index=True, column_config={"Positive": positive})
    with right:
        st.dataframe(by_agent, hide_index=True, column_config={"Positive": positive})
