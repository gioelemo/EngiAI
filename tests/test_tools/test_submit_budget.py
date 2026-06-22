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
    get_submit_count,
    reset_submit_count,
    set_submit_budget,
    submit_slurm_job,
)


@pytest.fixture(autouse=True)
def _isolate_budget_state():
    """Module-global budget state is reset around every test for isolation."""
    _submit_counts.clear()
    set_submit_budget(None)
    set_session_id("budget_test")
    yield
    _submit_counts.clear()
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
    assert get_submit_count("s1") == 2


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
    assert get_submit_count("s1") == 0

    # One full run consumes the single-job budget; the next full run is blocked.
    assert submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "success"
    assert submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "failed"
    assert get_submit_count("s1") == 1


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
    assert get_submit_count("s1") == 1
    assert get_submit_count("s2") == 1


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
    assert get_submit_count("s1") == 0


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
    assert get_submit_count("s1") == 0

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
    assert get_submit_count("s1") == 0
    assert submit_slurm_job.invoke({"slurm_file": full_slurm})["status"] == "success"
