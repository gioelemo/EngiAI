"""Tests for the per-trial full-training-job submission budget in src/tools/hpc.py.

The budget is a cost guardrail for the ``training_code_*`` benchmark: ``submit_slurm_job``
caps the number of *full* training jobs a single trial may submit. The local 1-epoch
dryrun and the cluster ``dryrun_*`` job never count, the counter is isolated per session
id (the eval harness sets a unique one per trial), and only *successful* submits consume
budget. ``None`` budget = disabled (interactive / non-training_code runs unchanged).
"""

from unittest.mock import Mock, patch

import pytest

from src.tools.engibench import set_session_id
from src.tools.hpc import (
    _submit_counts,
    _submit_job_ids,
    cancel_session_jobs,
    reset_submit_count,
    set_submit_budget,
    submit_slurm_job,
)


@pytest.fixture(autouse=True)
def _isolate_budget_state():
    """Module-global budget state is reset around every test for isolation."""
    _submit_counts.clear()
    _submit_job_ids.clear()
    set_submit_budget(None)
    set_session_id("budget_test")
    yield
    _submit_counts.clear()
    _submit_job_ids.clear()
    set_submit_budget(None)


@pytest.fixture
def mock_hpc_connection():
    """Mock HPCConnection so submit_job returns an id without touching SSH."""
    with patch("src.tools.hpc.HPCConnection") as mock_conn_class:
        mock_conn = Mock()
        mock_conn.submit_job.return_value = "99999"
        mock_conn_class.return_value = mock_conn
        yield mock_conn


@pytest.fixture
def full_slurm(tmp_path):
    """A full-run SLURM file (name does NOT start with ``dryrun_``)."""
    f = tmp_path / "train_x_beams2d_seed1.slurm"
    f.write_text("#!/bin/bash\necho train\n")
    return str(f)


@pytest.fixture
def dryrun_slurm(tmp_path):
    """A cluster dryrun SLURM file (name starts with ``dryrun_``)."""
    f = tmp_path / "dryrun_x_beams2d_seed1.slurm"
    f.write_text("#!/bin/bash\necho dryrun\n")
    return str(f)


@pytest.mark.unit
def test_budget_blocks_submit_past_k(mock_hpc_connection, full_slurm):
    """With budget=2, the first two full submits succeed and the third is refused."""
    set_submit_budget(2)
    set_session_id("s1")

    r1 = submit_slurm_job.invoke({"slurm_file": full_slurm})
    r2 = submit_slurm_job.invoke({"slurm_file": full_slurm})
    r3 = submit_slurm_job.invoke({"slurm_file": full_slurm})

    assert r1["status"] == "success"
    assert r2["status"] == "success"
    assert r3["status"] == "failed"
    assert "budget exhausted" in r3["message"].lower()
    # The blocked submit never reached the cluster, and didn't consume budget.
    assert mock_hpc_connection.submit_job.call_count == 2
    assert _submit_counts.get("s1", 0) == 2


@pytest.mark.unit
@pytest.mark.usefixtures("mock_hpc_connection")
def test_dryrun_submit_never_counts(full_slurm, dryrun_slurm):
    """A ``dryrun_*`` submit is unlimited and does not consume the full-run budget."""
    set_submit_budget(1)
    set_session_id("s1")

    # Several dryrun submits: all allowed, none counted.
    for _ in range(3):
        assert (
            submit_slurm_job.invoke({"slurm_file": dryrun_slurm})["status"] == "success"
        )
    assert _submit_counts.get("s1", 0) == 0

    # One full run consumes the single-job budget; the next full run is blocked.
    assert submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "success"
    assert submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "failed"
    assert _submit_counts.get("s1", 0) == 1


@pytest.mark.unit
@pytest.mark.usefixtures("mock_hpc_connection")
def test_counters_isolated_per_session(full_slurm):
    """Each trial (session id) gets its own budget."""
    set_submit_budget(1)

    set_session_id("s1")
    assert submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "success"
    assert submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "failed"

    # A different session starts fresh.
    set_session_id("s2")
    assert submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "success"
    assert _submit_counts.get("s1", 0) == 1
    assert _submit_counts.get("s2", 0) == 1


@pytest.mark.unit
@pytest.mark.usefixtures("mock_hpc_connection")
def test_no_budget_is_unlimited(full_slurm):
    """``None`` budget (default / non-training_code runs) imposes no cap."""
    set_submit_budget(None)
    set_session_id("s1")

    for _ in range(5):
        assert (
            submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "success"
        )
    # Counter is not even tracked when the budget is disabled.
    assert _submit_counts.get("s1", 0) == 0


@pytest.mark.unit
def test_failed_submit_does_not_consume_budget(full_slurm):
    """A submission that errors out did not run a GPU job, so it costs no budget."""
    set_submit_budget(2)
    set_session_id("s1")

    with patch("src.tools.hpc.HPCConnection") as mock_conn_class:
        mock_conn = Mock()
        mock_conn.submit_job.side_effect = RuntimeError("sbatch down")
        mock_conn_class.return_value = mock_conn
        assert submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "failed"
    assert _submit_counts.get("s1", 0) == 0

    # Budget fully intact: two real submits still allowed, third blocked.
    with patch("src.tools.hpc.HPCConnection") as mock_conn_class:
        mock_conn = Mock()
        mock_conn.submit_job.return_value = "1"
        mock_conn_class.return_value = mock_conn
        assert (
            submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "success"
        )
        assert (
            submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "success"
        )
        assert submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "failed"


@pytest.mark.unit
@pytest.mark.usefixtures("mock_hpc_connection")
def test_reset_submit_count_clears_session(full_slurm):
    """reset_submit_count gives a session a fresh budget (per-trial reset)."""
    set_submit_budget(1)
    set_session_id("s1")

    assert submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "success"
    assert submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "failed"

    reset_submit_count("s1")
    assert _submit_counts.get("s1", 0) == 0
    assert submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "success"


# ---------------------------------------------------------------------------
# Orphan-job cleanup: cancel_session_jobs scancels a trial's in-flight jobs at
# teardown so a dead/aborted trial leaves nothing PENDING on the cluster.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_submit_records_job_ids_for_cleanup(full_slurm):
    """Each successful full-run submit records its job id under the session."""
    set_submit_budget(3)
    set_session_id("s1")
    with patch("src.tools.hpc.HPCConnection") as mock_conn_class:
        mock_conn = Mock()
        mock_conn.submit_job.side_effect = ["111", "222"]
        mock_conn_class.return_value = mock_conn
        submit_slurm_job.invoke({"slurm_file": full_slurm})
        submit_slurm_job.invoke({"slurm_file": full_slurm})
    assert _submit_job_ids["s1"] == ["111", "222"]


@pytest.mark.unit
def test_cancel_session_jobs_scancels_all_in_one_call(full_slurm):
    """cancel_session_jobs batch-scancels every recorded id in a single SSH call."""
    set_submit_budget(3)
    set_session_id("s1")
    with patch("src.tools.hpc.HPCConnection") as mock_conn_class:
        mock_conn = Mock()
        mock_conn.submit_job.side_effect = ["111", "222"]
        mock_conn_class.return_value = mock_conn
        submit_slurm_job.invoke({"slurm_file": full_slurm})
        submit_slurm_job.invoke({"slurm_file": full_slurm})

        cancelled = cancel_session_jobs("s1")

    assert cancelled == ["111", "222"]
    mock_conn.run_command.assert_called_once_with("scancel 111 222")


@pytest.mark.unit
def test_cancel_session_jobs_noop_without_jobs():
    """No recorded jobs -> no connection opened, no scancel, returns empty."""
    with patch("src.tools.hpc.HPCConnection") as mock_conn_class:
        result = cancel_session_jobs("never_submitted")
    assert result == []
    mock_conn_class.assert_not_called()


@pytest.mark.unit
@pytest.mark.usefixtures("mock_hpc_connection")
def test_dryrun_submit_not_recorded_for_cleanup(dryrun_slurm):
    """A dryrun submit is not a real GPU job -> not tracked for cancellation."""
    set_submit_budget(3)
    set_session_id("s1")
    submit_slurm_job.invoke({"slurm_file": dryrun_slurm})
    assert "s1" not in _submit_job_ids


@pytest.mark.unit
@pytest.mark.usefixtures("mock_hpc_connection")
def test_reset_submit_count_clears_job_ids(full_slurm):
    """reset_submit_count (per-trial teardown) frees the recorded job ids too."""
    set_submit_budget(3)
    set_session_id("s1")
    submit_slurm_job.invoke({"slurm_file": full_slurm})
    assert _submit_job_ids.get("s1")

    reset_submit_count("s1")
    assert "s1" not in _submit_job_ids


@pytest.mark.unit
def test_cancel_session_jobs_best_effort_swallows_errors(full_slurm):
    """An SSH failure during teardown must not raise (teardown stays safe)."""
    set_submit_budget(3)
    set_session_id("s1")
    with patch("src.tools.hpc.HPCConnection") as mock_conn_class:
        mock_conn = Mock()
        mock_conn.submit_job.return_value = "111"
        mock_conn_class.return_value = mock_conn
        submit_slurm_job.invoke({"slurm_file": full_slurm})

        mock_conn.run_command.side_effect = RuntimeError("ssh down")
        # Must not raise despite the SSH error.
        cancelled = cancel_session_jobs("s1")
    assert cancelled == ["111"]
