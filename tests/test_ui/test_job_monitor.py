"""The SLURM job monitor at the bottom of the chat page.

It used to end the page with ``time.sleep(interval)`` and ``st.rerun()``: while
any monitored job was active, the whole chat page -- history and whiteboard
included -- stayed "running" and redrew itself every interval. It now refreshes
on a fragment timer, so only the monitor reruns, and the timer stops once every
job has finished. Each refresh asks the cluster about every job over SSH.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from src.ui import streamlit_app
from src.ui.job_badges import job_state_badge
from src.ui.streamlit_app import job_monitor_refresh_every
from tests.test_ui.conftest import make_st


def _jobs(*completed: bool) -> dict[str, dict[str, Any]]:
    return {
        f"{i}": {"job_id": f"{i}", "state": "R", "is_completed": done}
        for i, done in enumerate(completed)
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("completed", "expected"),
    [((False,), 60), ((True, False), 60), ((True, True), None), ((), None)],
)
def test_refresh_only_while_a_job_is_active(
    completed: tuple[bool, ...], expected: int | None
) -> None:
    assert job_monitor_refresh_every(_jobs(*completed), 60) == expected


@pytest.mark.unit
def test_monitor_runs_on_a_fragment_timer_not_a_page_sleep() -> None:
    """The page must not sleep or rerun; the monitor's own timer does the work."""
    st = make_st(monitored_jobs=_jobs(False), job_monitor_refresh_interval=30)

    with (
        patch.object(streamlit_app, "st", st),
        patch.object(streamlit_app.time, "sleep") as sleep,
    ):
        streamlit_app.render_job_monitor_compact()

    sleep.assert_not_called()
    st.rerun.assert_not_called()
    st.fragment.assert_called_once()
    assert st.fragment.call_args.kwargs["run_every"] == 30


@pytest.mark.unit
def test_finished_jobs_start_no_timer() -> None:
    st = make_st(monitored_jobs=_jobs(True, True))

    with patch.object(streamlit_app, "st", st):
        streamlit_app.render_job_monitor_compact()

    assert st.fragment.call_args.kwargs["run_every"] is None


def _refresh(st: Any, now_completed: bool) -> None:
    """One timer tick, with the cluster reporting every job as ``now_completed``."""

    def show_row(job_id: str, status: dict[str, Any]) -> None:
        st.session_state.monitored_jobs[job_id]["is_completed"] = status["is_completed"]

    with (
        patch.object(streamlit_app, "st", st),
        patch.object(
            streamlit_app,
            "get_job_status_display",
            return_value={"success": True, "is_completed": now_completed},
        ),
        patch.object(streamlit_app, "_display_compact_job_row", side_effect=show_row),
    ):
        streamlit_app._job_monitor_body()


@pytest.mark.unit
def test_last_job_finishing_reruns_the_page_once_to_stop_the_timer() -> None:
    """A fragment keeps its timer until the page reruns, so the body asks for one."""
    st = make_st(monitored_jobs=_jobs(False))

    _refresh(st, now_completed=True)

    st.rerun.assert_called_once_with()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("before", "now_completed"),
    [((False,), False), ((True,), True)],  # still running; already finished
)
def test_no_page_rerun_otherwise(before: tuple[bool, ...], now_completed: bool) -> None:
    st = make_st(monitored_jobs=_jobs(*before))

    _refresh(st, now_completed=now_completed)

    st.rerun.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("state", "label", "color"),
    [
        ("R", "Running", "blue"),
        ("RUNNING", "Running", "blue"),
        ("PD", "Pending", "orange"),
        ("CG", "Completing", "blue"),
        ("S", "Suspended", "orange"),
        ("NF", "NF", "gray"),  # a code without a badge of its own is shown as is
    ],
)
def test_a_queued_job_shows_its_state(state: str, label: str, color: str) -> None:
    badge = job_state_badge({"success": True, "state": state, "is_completed": False})

    assert (badge["label"], badge["color"]) == (label, color)
    assert state in badge["help"]


@pytest.mark.unit
def test_a_job_that_left_the_queue_is_finished_not_completed() -> None:
    """squeue cannot tell a job that succeeded from one that failed."""
    badge = job_state_badge(
        {"success": True, "state": "COMPLETED", "is_completed": True}
    )

    assert (badge["label"], badge["color"]) == ("Finished", "gray")
    assert "exit status" in badge["help"]


@pytest.mark.unit
def test_a_failed_status_check_says_why() -> None:
    badge = job_state_badge(
        {"success": False, "state": "ERROR", "error": "SSH connection failed"}
    )

    assert (badge["label"], badge["color"]) == ("Status unavailable", "red")
    assert badge["help"] == "SSH connection failed"
