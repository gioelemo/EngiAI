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


# ---------------------------------------------------------------------------
# What a status check reports
# ---------------------------------------------------------------------------

_SQUEUE_RUNNING = (
    "JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)\n"
    "4242   gpu.4h       train    lab   R       1:02      1 eu-g1-001"
)


def _ssh_connection(**run):
    """A real HPCConnection whose remote commands are faked."""
    from unittest.mock import MagicMock

    from src.tools.connection import HPCConnection

    with patch("src.tools.connection.Connection"):
        conn = HPCConnection(host_alias="euler")
    conn.run_command = MagicMock(**run)
    return conn


def _status(conn) -> dict[str, Any]:
    st = make_st(hpc_connections={"euler": conn})
    with patch.object(streamlit_app, "st", st):
        return streamlit_app.get_job_status_display("4242", host_alias="euler")


@pytest.mark.unit
def test_a_queued_job_reports_its_squeue_state() -> None:
    status = _status(_ssh_connection(return_value=_SQUEUE_RUNNING))
    assert (status["state"], status["is_completed"], status["success"]) == (
        "R",
        False,
        True,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "squeue_output",
    ["", "JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)"],
    ids=["empty", "header-only"],
)
def test_a_job_no_longer_in_the_queue_is_finished(squeue_output: str) -> None:
    status = _status(_ssh_connection(return_value=squeue_output))
    assert (status["state"], status["is_completed"]) == ("COMPLETED", True)


@pytest.mark.unit
def test_a_purged_job_id_is_finished() -> None:
    """Once SLURM forgets a job, squeue -j fails with 'Invalid job id': it is gone."""
    error = RuntimeError(
        "SSH command failed: squeue -j 4242\n"
        "Error: slurm_load_jobs error: Invalid job id specified"
    )
    status = _status(_ssh_connection(side_effect=error))
    assert (status["state"], status["is_completed"], status["success"]) == (
        "COMPLETED",
        True,
        True,
    )


@pytest.mark.unit
def test_a_failed_ssh_check_is_not_reported_as_finished() -> None:
    """Regression: HPCConnection returns the SSH error as text, a single line,
    which used to read as 'no longer in the queue' -> COMPLETED. The badge then
    said Finished and the monitor stopped refreshing while the job still ran."""
    error = RuntimeError("ssh: connect to host euler port 22: Operation timed out")
    status = _status(_ssh_connection(side_effect=error))

    assert status["success"] is False
    assert status["is_completed"] is False
    assert "Operation timed out" in status["error"]
    assert job_state_badge(status)["label"] == "Status unavailable"


@pytest.mark.unit
def test_an_unreachable_cluster_is_an_error_not_a_crash() -> None:
    st = make_st()
    with (
        patch.object(streamlit_app, "st", st),
        patch(
            "src.tools.hpc.create_hpc_connection", side_effect=RuntimeError("no alias")
        ),
    ):
        status = streamlit_app.get_job_status_display("1", host_alias="euler")

    assert status == {
        "job_id": "1",
        "state": "ERROR",
        "is_completed": False,
        "error": "no alias",
        "success": False,
    }


@pytest.mark.unit
def test_one_ssh_connection_is_kept_per_host() -> None:
    """Each refresh reuses the connection instead of opening a new one."""
    from config import config

    st = make_st(session_id="sess-1")
    with (
        patch.object(streamlit_app, "st", st),
        patch.object(config, "hpc_host_alias", "euler"),
        patch(
            "src.tools.hpc.create_hpc_connection",
            side_effect=lambda alias, **_: f"conn:{alias}",
        ) as create,
    ):
        first = streamlit_app.get_orcreate_hpc_connection()
        again = streamlit_app.get_orcreate_hpc_connection("euler")
        other = streamlit_app.get_orcreate_hpc_connection("leonhard")

    assert first is again == "conn:euler"
    assert other == "conn:leonhard"
    assert [c.args[0] for c in create.call_args_list] == ["euler", "leonhard"]
    # Passed explicitly: the monitor's fragment reruns bind no session.
    assert {c.kwargs["session_id"] for c in create.call_args_list} == {"sess-1"}


# ---------------------------------------------------------------------------
# The monitor's rows
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_adding_a_job_starts_it_unfinished() -> None:
    st = make_st()
    with patch.object(streamlit_app, "st", st):
        streamlit_app.add_job_to_monitor("77")

    entry = st.session_state.monitored_jobs["77"]
    assert (entry["job_id"], entry["state"], entry["is_completed"]) == (
        "77",
        "SUBMITTED",
        False,
    )


def _row_st(jobs: dict[str, Any], *, remove: bool = False):
    from unittest.mock import MagicMock

    st = make_st(monitored_jobs=jobs)
    cols = (MagicMock(), MagicMock(), MagicMock())
    st.columns.return_value = cols
    st.button.return_value = remove
    return st


@pytest.mark.unit
def test_a_row_records_the_latest_status() -> None:
    st = _row_st({"77": {"state": "PD", "is_completed": False, "last_check": 0}})
    with patch.object(streamlit_app, "st", st):
        streamlit_app._display_compact_job_row(
            "77",
            {"success": True, "state": "R", "is_completed": False, "raw_output": "…"},
        )

    entry = st.session_state.monitored_jobs["77"]
    assert entry["state"] == "R" and entry["last_check"] > 0
    assert st.badge.call_args.kwargs["label"] == "Running"


@pytest.mark.unit
def test_a_failed_check_keeps_the_last_known_state() -> None:
    """An unavailable status must not overwrite what the job last reported."""
    st = _row_st({"77": {"state": "R", "is_completed": False, "last_check": 0}})
    with patch.object(streamlit_app, "st", st):
        streamlit_app._display_compact_job_row(
            "77",
            {"success": False, "state": "ERROR", "is_completed": False, "error": "x"},
        )

    assert st.session_state.monitored_jobs["77"] == {
        "state": "R",
        "is_completed": False,
        "last_check": 0,
    }


class _RerunError(Exception):
    """Stands in for Streamlit's rerun, which raises to end the script."""


@pytest.mark.unit
def test_removing_a_row_drops_the_job() -> None:
    st = _row_st({"77": {"state": "R", "is_completed": False}}, remove=True)
    st.rerun.side_effect = _RerunError
    with patch.object(streamlit_app, "st", st), pytest.raises(_RerunError):
        streamlit_app._display_compact_job_row(
            "77",
            {"success": True, "state": "R", "is_completed": False, "raw_output": "…"},
        )

    assert "77" not in st.session_state.monitored_jobs
