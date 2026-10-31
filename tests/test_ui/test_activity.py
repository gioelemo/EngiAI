"""The activity panel's tracker: what it draws, what it keeps, how it ends.

``tests/test_agents/test_supervisor_events.py`` checks that a real run delivers
these events; these tests drive the tracker with them directly, against a fake
``st.status`` that records every call, so they need no running app. Each step
is drawn as an ``st.expander(type="step")``, and Streamlit ends a timeline at a
step with no content, so every step must have a detail.
"""

from __future__ import annotations

import contextlib
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import pytest

from src.agents.supervisor_agent import ROUTE_EVENT
from src.ui.activity import ActivityTracker, format_duration

with contextlib.suppress(ImportError):
    from streamlit.testing.v1 import AppTest


class _FakeExpander:
    def __init__(self, calls: list[tuple[Any, ...]], where: str, **params: Any) -> None:
        self._calls, self._where, self._params = calls, where, params

    def markdown(self, detail: str) -> None:
        self._calls.append((self._where, self._params["label"], detail, self._params))


class _FakeSlot:
    def __init__(self, calls: list[tuple[Any, ...]]) -> None:
        self._calls = calls

    def expander(self, label: str, **params: Any) -> _FakeExpander:
        return _FakeExpander(self._calls, "slot", label=label, **params)


class _FakeStatus:
    """Records what the tracker draws, in order."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def expander(self, label: str, **params: Any) -> _FakeExpander:
        return _FakeExpander(self.calls, "step", label=label, **params)

    def empty(self) -> _FakeSlot:
        return _FakeSlot(self.calls)

    def update(self, **kwargs: Any) -> None:
        self.calls.append(("update", kwargs))


def _on_script_thread(value: bool):
    return patch.object(
        ActivityTracker, "_on_script_thread", staticmethod(lambda: value)
    )


def _route(
    tracker: ActivityTracker, agent: str, reasoning: str = "", **extra: Any
) -> None:
    tracker.on_custom_event(
        ROUTE_EVENT, {"agent": agent, "reasoning": reasoning, **extra}, run_id=uuid4()
    )


def _tool(
    tracker: ActivityTracker, name: str, *, fail: bool = False, **start: Any
) -> None:
    run_id = uuid4()
    tracker.on_tool_start(
        {"name": name}, start.pop("input_str", "{}"), run_id=run_id, **start
    )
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
    """A delegation with two tools: a route step, two tool steps, a summary."""
    tracker = ActivityTracker()

    _route(tracker, "hpc_agent", "the user asked about a SLURM job")
    _tool(tracker, "get_slurm_job_status")
    _tool(tracker, "download_job_outputs", fail=True)
    _route(tracker, "FINISH")
    record = tracker.finish()

    route, ok, failed = record["steps"]
    assert route == {
        "icon": ":material/alt_route:",
        "label": "Routed to **HPC agent**",
        "detail": "the user asked about a SLURM job",
    }
    assert ok["icon"] == ":material/check:"
    assert ok["label"].startswith("`get_slurm_job_status` · ")
    assert ok["detail"] == "Completed."
    assert failed["icon"] == ":material/error:"
    assert failed["label"].startswith("`download_job_outputs` failed · ")
    assert failed["detail"] == "RuntimeError: boom"
    assert record["summary"].startswith("Done in ")
    assert record["summary"].endswith(" · HPC agent · 2 tools")
    assert record["agents"] == ["HPC agent"], "what answer ratings are totalled by"


@pytest.mark.unit
def test_direct_answer_names_no_agent() -> None:
    tracker = ActivityTracker()

    _route(tracker, "supervisor_response", "a capability question")
    record = tracker.finish()

    assert record["steps"] == [
        {
            "icon": ":material/chat:",
            "label": "Answering directly",
            "detail": "a capability question",
        }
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
def test_long_reasons_are_cut_in_the_detail() -> None:
    tracker = ActivityTracker()

    _route(tracker, "rag_agent", "x" * 2000)

    detail = tracker.record()["steps"][0]["detail"]
    assert detail.endswith("…")
    assert len(detail) <= 600


@pytest.mark.unit
def test_every_step_has_content_so_the_timeline_stays_connected() -> None:
    """Streamlit ends a timeline at a step without content."""
    tracker = ActivityTracker()

    _route(tracker, "search_agent")  # no reason given
    _tool(tracker, "web_search")
    tracker.on_tool_start({"name": "slow"}, "{}", run_id=uuid4())
    record = tracker.finish()

    assert all(step["detail"] for step in record["steps"])


@pytest.mark.unit
def test_a_tool_still_running_at_the_end_is_marked() -> None:
    """A run paused or stopped mid-tool must not leave a "Running…" step behind."""
    tracker = ActivityTracker()
    tracker.on_tool_start({"name": "run_command"}, "{}", run_id=uuid4())

    record = tracker.finish(waiting=True)

    [step] = record["steps"]
    assert step["icon"] == ":material/pause:"
    assert step["label"].startswith("`run_command` did not finish · ")
    assert record["summary"].startswith("Waiting for your confirmation in ")


@pytest.mark.unit
def test_a_redirect_says_what_the_router_wanted() -> None:
    """When the loop guard overrides the router, the step explains why."""
    tracker = ActivityTracker()

    _route(
        tracker, "excalidraw_agent", "sketch it", redirected_from="engineering_agent"
    )

    [step] = tracker.record()["steps"]
    assert step["label"] == "Routed to **Whiteboard agent** (redirected)"
    assert step["detail"].startswith("The router picked Engineering agent again")
    assert step["detail"].endswith("sketch it")


@pytest.mark.unit
@pytest.mark.parametrize(
    "start",
    [
        {"inputs": {"clarification_request": "Which rmin should I use?"}},
        {"input_str": "{'clarification_request': 'Which rmin should I use?'}"},
    ],
)
def test_a_clarification_shows_the_question_and_is_not_counted(
    start: dict[str, Any],
) -> None:
    """Asking the user something is not work done, so it is not a "tool".

    The question is read from the tool's input; LangChain passes it either as a
    dict or only as its string form.
    """
    tracker = ActivityTracker()

    _route(tracker, "engineering_agent", "optimize a beam")
    _tool(tracker, "ask_human_for_clarification", **start)
    record = tracker.finish()

    assert record["steps"][1] == {
        "icon": ":material/help:",
        "label": "Asked you a question",
        "detail": "Which rmin should I use?",
    }
    assert record["summary"].endswith(" · Engineering agent"), "no tool count"


@pytest.mark.unit
def test_live_panel_swaps_the_running_step_and_collapses() -> None:
    """Lines are drawn as steps as they happen; a tool's step is replaced in place."""
    status = _FakeStatus()
    with _on_script_thread(True):
        tracker = ActivityTracker(status)
        _route(tracker, "search_agent", "web research")
        _tool(tracker, "web_search")
        record = tracker.finish()

    route, running, done, collapse = status.calls
    assert route[:3] == ("step", "Routed to **Search agent**", "web research")
    assert route[3]["type"] == "step"
    assert running[:3] == ("slot", "Running `web_search`…", "Running…")
    assert done[0] == "slot", "the finished step must replace the running one"
    assert done[1].startswith("`web_search` · ")
    assert collapse == (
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
    assert status.calls == [], "nothing may be drawn from a foreign thread"

    with _on_script_thread(True):
        tracker.finish()

    assert status.calls[0][:3] == ("step", "Routed to **ArXiv agent**", "paper search")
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


def _history_script() -> None:
    from src.ui.activity import render_activity

    step = {
        "icon": ":material/check:",
        "label": "`web_search` · 2 s",
        "detail": "Completed.",
    }
    timeline = {"summary": "Done in 2 s · Search agent · 1 tool", "steps": [step, step]}
    legacy = {
        "summary": "Done in 3 s",
        "steps": [":material/check: `web_search` · 3 s"],
    }
    records: list[dict[str, Any]] = [timeline, timeline, legacy]
    for idx, record in enumerate(records):
        render_activity(record, idx)


@pytest.mark.unit
def test_history_renders_timelines_and_older_records() -> None:
    """Saved answers render: repeated identical steps, and pre-timeline lines.

    Answers saved before the timeline hold plain strings and must still show.
    Identical steps (same tool, same duration) across answers must not clash.
    """
    app = AppTest.from_function(_history_script, default_timeout=60).run()

    assert not app.exception
    labels = [e.label for e in app.expander]
    assert labels.count("`web_search` · 2 s") == 4
    assert any(m.value == ":material/check: `web_search` · 3 s" for m in app.markdown)
