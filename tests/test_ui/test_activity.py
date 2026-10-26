"""The activity panel's tracker: what it draws, what it keeps, how it ends.

``tests/test_agents/test_supervisor_events.py`` checks that a real run delivers
these events; these tests drive the tracker with them directly, against a fake
``st.status`` that records every call, so they need no running app.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch
from uuid import uuid4

import pytest

from src.agents.supervisor_agent import ROUTE_EVENT
from src.ui.activity import ActivityTracker, format_duration


class _FakeSlot:
    def __init__(self, calls: list[tuple[str, Any]]) -> None:
        self._calls = calls

    def markdown(self, text: str) -> None:
        self._calls.append(("slot", text))


class _FakeStatus:
    """Records what the tracker writes, in order."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def markdown(self, text: str) -> None:
        self.calls.append(("line", text))

    def empty(self) -> _FakeSlot:
        return _FakeSlot(self.calls)

    def update(self, **kwargs: Any) -> None:
        self.calls.append(("update", kwargs))


def _on_script_thread(value: bool):
    return patch.object(
        ActivityTracker, "_on_script_thread", staticmethod(lambda: value)
    )


def _route(tracker: ActivityTracker, agent: str, reasoning: str = "") -> None:
    tracker.on_custom_event(
        ROUTE_EVENT, {"agent": agent, "reasoning": reasoning}, run_id=uuid4()
    )


def _tool(tracker: ActivityTracker, name: str, *, fail: bool = False) -> None:
    run_id = uuid4()
    tracker.on_tool_start({"name": name}, "{}", run_id=run_id)
    if fail:
        tracker.on_tool_error(RuntimeError("boom"), run_id=run_id)
    else:
        tracker.on_tool_end("ok", run_id=run_id)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0.2, "<1 s"), (12.4, "12 s"), (60, "1 min"), (125, "2 min 5 s")],
)
def test_format_duration(seconds: float, expected: str) -> None:
    assert format_duration(seconds) == expected


@pytest.mark.unit
def test_routes_and_tools_become_steps_and_a_summary() -> None:
    """A delegation with two tools reads as a route line, two tool lines, a summary."""
    tracker = ActivityTracker()

    _route(tracker, "hpc_agent", "the user asked about a SLURM job")
    _tool(tracker, "get_slurm_job_status")
    _tool(tracker, "download_job_outputs", fail=True)
    _route(tracker, "FINISH")
    record = tracker.finish()

    steps = record["steps"]
    assert steps[0] == (
        ":material/alt_route: Routed to **HPC agent** — the user asked about a SLURM job"
    )
    assert steps[1].startswith(":material/check: `get_slurm_job_status` · ")
    assert steps[2].startswith(":material/error: `download_job_outputs` failed · ")
    assert len(steps) == 3, "FINISH must not add a line"
    assert record["summary"].startswith("Done in ")
    assert record["summary"].endswith(" · HPC agent · 2 tools")


@pytest.mark.unit
def test_direct_answer_names_no_agent() -> None:
    tracker = ActivityTracker()

    _route(tracker, "supervisor_response", "a capability question")
    record = tracker.finish()

    assert record["steps"] == [
        ":material/chat: Answering directly — a capability question"
    ]
    assert " · " not in record["summary"], "no agent and no tools to list"


@pytest.mark.unit
def test_each_agent_is_listed_once_in_order() -> None:
    tracker = ActivityTracker()

    _route(tracker, "engineering_agent")
    _route(tracker, "excalidraw_agent")
    _route(tracker, "engineering_agent")

    assert tracker.summary().endswith(" · Engineering agent, Whiteboard agent")


@pytest.mark.unit
def test_long_reasons_are_cut() -> None:
    tracker = ActivityTracker()

    _route(tracker, "rag_agent", "x" * 500)

    line = tracker.record()["steps"][0]
    assert line.endswith("…")
    assert len(line) < 300


@pytest.mark.unit
def test_a_tool_still_running_at_the_end_is_marked() -> None:
    """A run paused or stopped mid-tool must not leave a "Running…" step behind."""
    tracker = ActivityTracker()
    tracker.on_tool_start({"name": "run_command"}, "{}", run_id=uuid4())

    record = tracker.finish(waiting=True)

    assert record["steps"][0].startswith(
        ":material/pause: `run_command` did not finish"
    )
    assert record["summary"].startswith("Waiting for your confirmation in ")


@pytest.mark.unit
def test_live_panel_replaces_the_running_line_and_collapses() -> None:
    """On the script thread, lines are drawn as they happen and the panel collapses."""
    status = _FakeStatus()
    with _on_script_thread(True):
        tracker = ActivityTracker(status)
        _route(tracker, "search_agent", "web research")
        _tool(tracker, "web_search")
        record = tracker.finish()

    assert status.calls[0] == (
        "line",
        ":material/alt_route: Routed to **Search agent** — web research",
    )
    assert status.calls[1] == (
        "slot",
        ":material/progress_activity: Running `web_search`…",
    )
    assert status.calls[2][0] == "slot"
    assert status.calls[2][1].startswith(":material/check: `web_search` · ")
    assert status.calls[3] == (
        "update",
        {"label": record["summary"], "state": "complete", "expanded": False},
    )


@pytest.mark.unit
def test_events_off_the_script_thread_are_buffered_not_dropped() -> None:
    """A callback from another thread cannot write to the page; it waits instead."""
    status = _FakeStatus()
    tracker = ActivityTracker(status)

    with _on_script_thread(False):
        _route(tracker, "arxiv_agent", "paper search")
    assert status.calls == [], "nothing may be written from a foreign thread"

    with _on_script_thread(True):
        tracker.finish()

    assert status.calls[0] == (
        "line",
        ":material/alt_route: Routed to **ArXiv agent** — paper search",
    )
    assert status.calls[-1][0] == "update"


@pytest.mark.unit
def test_fail_keeps_the_steps_open() -> None:
    status = _FakeStatus()
    with _on_script_thread(True):
        tracker = ActivityTracker(status)
        _route(tracker, "prusa_agent")
        tracker.fail()

    label, update = status.calls[-1]
    assert label == "update"
    assert update["state"] == "error"
    assert update["expanded"] is True
    assert update["label"].startswith("Stopped by an error after ")


@pytest.mark.unit
def test_other_custom_events_are_ignored() -> None:
    tracker = ActivityTracker()

    tracker.on_custom_event("something_else", {"agent": "hpc_agent"}, run_id=uuid4())
    tracker.on_custom_event(ROUTE_EVENT, "not a dict", run_id=uuid4())

    assert tracker.record()["steps"] == []


@pytest.mark.unit
def test_a_redirect_says_what_the_router_wanted() -> None:
    """When the loop guard overrides the router, the route line explains why."""
    tracker = ActivityTracker()

    tracker.on_custom_event(
        ROUTE_EVENT,
        {
            "agent": "excalidraw_agent",
            "reasoning": "sketch it",
            "redirected_from": "engineering_agent",
        },
        run_id=uuid4(),
    )

    assert tracker.record()["steps"] == [
        ":material/alt_route: Routed to **Whiteboard agent** "
        "(redirected: the router picked Engineering agent again) — sketch it"
    ]


@pytest.mark.unit
def test_a_clarification_reads_as_a_question_and_is_not_counted() -> None:
    """Asking the user something is not work done, so it is not a "tool"."""
    tracker = ActivityTracker()

    _route(tracker, "engineering_agent", "optimize a beam")
    _tool(tracker, "ask_human_for_clarification")
    record = tracker.finish()

    assert record["steps"][1] == ":material/help: Asked you a question"
    assert record["summary"].endswith(" · Engineering agent"), "no tool count"
