"""
Tests for HPC connection module (SSH and SFTP operations).

These tests mock Fabric connections to ensure they run in CI without
requiring actual SSH access to an HPC cluster.
"""

from unittest.mock import Mock, patch

import pytest

from src.tools.connection import HPCConnection

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def mock_fabric_connection():
    """Mock Fabric Connection object."""
    with patch("src.tools.connection.Connection") as mock_conn_class:
        mock_conn = Mock()
        mock_conn_class.return_value = mock_conn
        yield mock_conn


@pytest.fixture
def temp_slurm_file(tmp_path):
    """Create a temporary SLURM script file."""
    slurm_file = tmp_path / "test_job.slurm"
    slurm_file.write_text("""#!/bin/bash
#SBATCH --job-name=test
#SBATCH --time=01:00:00

echo "Test"
""")
    return slurm_file


# ============================================================================
# INITIALIZATION TESTS
# ============================================================================


@pytest.mark.unit
def test_hpc_connection_init_success(mock_fabric_connection):
    """Test successful HPC connection initialization."""
    hpc = HPCConnection(host_alias="euler")

    assert hpc.host_alias == "euler"
    assert hpc.connection == mock_fabric_connection


@pytest.mark.unit
def test_hpc_connection_init_failure():
    """Test HPC connection initialization failure."""
    with patch(
        "src.tools.connection.Connection",
        side_effect=RuntimeError("Connection failed"),
    ):
        with pytest.raises(RuntimeError) as exc_info:
            HPCConnection(host_alias="invalid_host")

        assert "Failed to connect to 'invalid_host'" in str(exc_info.value)
        assert "Make sure:" in str(exc_info.value)


# ============================================================================
# RUN COMMAND TESTS
# ============================================================================


@pytest.mark.unit
def test_run_command_success(mock_fabric_connection):
    """Test running a successful command."""
    mock_result = Mock()
    mock_result.failed = False
    mock_result.stdout = "Command output\n"
    mock_fabric_connection.run.return_value = mock_result

    hpc = HPCConnection(host_alias="euler")
    output = hpc.run_command("pwd")

    assert output == "Command output"
    mock_fabric_connection.run.assert_called_once_with("pwd", hide=False, warn=False)


@pytest.mark.unit
def test_run_command_failure(mock_fabric_connection):
    """Test running a failed command."""
    mock_result = Mock()
    mock_result.failed = True
    mock_result.stderr = "Command not found"
    mock_fabric_connection.run.return_value = mock_result

    hpc = HPCConnection(host_alias="euler")

    with pytest.raises(RuntimeError) as exc_info:
        hpc.run_command("invalid_command")

    assert "SSH command failed" in str(exc_info.value)
    assert "Command not found" in str(exc_info.value)


# ============================================================================
# PUT FILE TESTS
# ============================================================================


@pytest.mark.unit
def test_put_file_success(mock_fabric_connection, temp_slurm_file):
    """Test successful file transfer."""
    mock_fabric_connection.run.return_value = Mock(stdout="/home/user", failed=False)

    hpc = HPCConnection(host_alias="euler")
    hpc.put_file(str(temp_slurm_file), "~/remote_file.slurm")

    # Verify put was called
    mock_fabric_connection.put.assert_called_once()
    call_args = mock_fabric_connection.put.call_args[0]
    assert str(temp_slurm_file) in call_args[0]


@pytest.mark.unit
def test_put_file_not_found():
    """Test file transfer with nonexistent file."""
    with patch("src.tools.connection.Connection"):
        hpc = HPCConnection(host_alias="euler")

        with pytest.raises(FileNotFoundError) as exc_info:
            hpc.put_file("/nonexistent/file.txt", "~/remote.txt")

        assert "Local file not found" in str(exc_info.value)


@pytest.mark.unit
def test_put_file_transfer_failure(mock_fabric_connection, temp_slurm_file):
    """Test handling of file transfer failure."""
    mock_fabric_connection.run.return_value = Mock(stdout="/home/user", failed=False)
    mock_fabric_connection.put.side_effect = Exception("Permission denied")

    hpc = HPCConnection(host_alias="euler")

    with pytest.raises(RuntimeError) as exc_info:
        hpc.put_file(str(temp_slurm_file), "~/remote.txt")

    assert "SFTP transfer failed" in str(exc_info.value)


@pytest.mark.unit
def test_put_file_with_absolute_path(mock_fabric_connection, temp_slurm_file):
    """Test file transfer with absolute remote path."""
    hpc = HPCConnection(host_alias="euler")
    hpc.put_file(str(temp_slurm_file), "/scratch/user/file.slurm")

    mock_fabric_connection.put.assert_called_once()
    call_args = mock_fabric_connection.put.call_args[0]
    assert "/scratch/user/file.slurm" in call_args[1]


# ============================================================================
# GET FILE TESTS
# ============================================================================


@pytest.mark.unit
def test_get_file_success(mock_fabric_connection, tmp_path):
    """Test successful file download."""
    local_path = tmp_path / "downloaded.txt"

    hpc = HPCConnection(host_alias="euler")
    hpc.get_file("~/remote_file.txt", str(local_path))

    mock_fabric_connection.get.assert_called_once()


@pytest.mark.unit
def test_get_file_failure(mock_fabric_connection, tmp_path):
    """Test handling of file download failure."""
    mock_fabric_connection.get.side_effect = RuntimeError(
        "SFTP download failed: File not found on remote"
    )
    local_path = tmp_path / "downloaded.txt"

    hpc = HPCConnection(host_alias="euler")

    with pytest.raises(RuntimeError) as exc_info:
        hpc.get_file("~/nonexistent.txt", str(local_path))

    assert "SFTP download failed" in str(exc_info.value)


# ============================================================================
# SUBMIT JOB TESTS
# ============================================================================


@pytest.mark.unit
def test_submit_job_success(mock_fabric_connection, temp_slurm_file):
    """Test successful job submission."""
    # Mock remote mkdir and put
    mock_fabric_connection.run.side_effect = [
        Mock(stdout="/home/user", failed=False),  # echo $HOME
        Mock(stdout="", failed=False),  # mkdir
        Mock(stdout="Submitted batch job 12345\n", failed=False),  # sbatch
    ]

    hpc = HPCConnection(host_alias="euler")
    job_id = hpc.submit_job(str(temp_slurm_file), remote_dir="~/jobs")

    assert job_id == "12345"
    # Verify sbatch was called
    assert any(
        "sbatch" in str(call) for call in mock_fabric_connection.run.call_args_list
    )


@pytest.mark.unit
def test_submit_job_invalid_file():
    """Test job submission with nonexistent file."""
    hpc = HPCConnection(host_alias="euler")

    with pytest.raises(FileNotFoundError):
        hpc.submit_job("/nonexistent/job.slurm")


@pytest.mark.unit
def test_submit_job_sbatch_failure(mock_fabric_connection, temp_slurm_file):
    """Test handling of sbatch failure."""
    mock_fabric_connection.run.side_effect = [
        Mock(stdout="/home/user", failed=False),  # echo $HOME
        Mock(stdout="", failed=False),  # mkdir
        Mock(stdout="", stderr="sbatch: error", failed=True),  # sbatch fails
    ]

    hpc = HPCConnection(host_alias="euler")

    with pytest.raises(RuntimeError) as exc_info:
        hpc.submit_job(str(temp_slurm_file))

    assert "sbatch failed" in str(exc_info.value) or "SSH command failed" in str(
        exc_info.value
    )


# ============================================================================
# JOB STATUS TESTS
# ============================================================================


@pytest.mark.unit
def test_get_job_status_running(mock_fabric_connection):
    """Test getting status of a running job."""
    mock_result = Mock()
    mock_result.failed = False
    mock_result.stdout = "12345 RUNNING  test_job"
    mock_fabric_connection.run.return_value = mock_result

    hpc = HPCConnection(host_alias="euler")
    status = hpc.get_job_status("12345")

    assert "RUNNING" in status
    mock_fabric_connection.run.assert_called_with(
        "squeue -j 12345", hide=False, warn=False
    )


@pytest.mark.unit
def test_get_job_status_completed(mock_fabric_connection):
    """Test getting status of completed job."""
    mock_result = Mock()
    mock_result.failed = False
    mock_result.stdout = ""  # squeue returns empty for completed jobs
    mock_fabric_connection.run.return_value = mock_result

    hpc = HPCConnection(host_alias="euler")
    status = hpc.get_job_status("12345")

    assert "not found" in status or status == ""


@pytest.mark.unit
def test_get_job_final_state_parses_sacct(mock_fabric_connection):
    """get_job_final_state returns (State, ExitCode) parsed from sacct."""
    mock_result = Mock()
    mock_result.failed = False
    mock_result.stdout = "FAILED|1:0\n"
    mock_fabric_connection.run.return_value = mock_result

    hpc = HPCConnection(host_alias="euler")
    state, exit_code = hpc.get_job_final_state("12345")

    assert state == "FAILED"
    assert exit_code == "1:0"
    mock_fabric_connection.run.assert_called_with(
        "sacct -j 12345 -n -P -X --format=State,ExitCode", hide=False, warn=False
    )


@pytest.mark.unit
def test_get_job_final_state_strips_cancelled_decoration(mock_fabric_connection):
    """sacct decorates some states (e.g. 'CANCELLED by 123'); keep the first token."""
    mock_result = Mock()
    mock_result.failed = False
    mock_result.stdout = "CANCELLED by 54321|0:15\n"
    mock_fabric_connection.run.return_value = mock_result

    hpc = HPCConnection(host_alias="euler")
    state, _ = hpc.get_job_final_state("12345")

    assert state == "CANCELLED"


@pytest.mark.unit
def test_get_job_final_state_empty_on_accounting_lag(mock_fabric_connection):
    """An empty sacct result (record not yet written) yields ('', '')."""
    mock_result = Mock()
    mock_result.failed = False
    mock_result.stdout = ""
    mock_fabric_connection.run.return_value = mock_result

    hpc = HPCConnection(host_alias="euler")
    assert hpc.get_job_final_state("12345") == ("", "")


# ============================================================================
# CANCEL JOB TESTS
# ============================================================================


@pytest.mark.unit
def test_cancel_job_success(mock_fabric_connection):
    """Test successful job cancellation."""
    mock_result = Mock()
    mock_result.failed = False
    mock_result.stdout = ""
    mock_fabric_connection.run.return_value = mock_result

    hpc = HPCConnection(host_alias="euler")
    hpc.cancel_job("12345")

    mock_fabric_connection.run.assert_called_with(
        "scancel 12345", hide=False, warn=False
    )


@pytest.mark.unit
def test_cancel_job_failure(mock_fabric_connection):
    """Test handling of cancellation failure."""
    mock_result = Mock()
    mock_result.failed = True
    mock_result.stderr = "Invalid job id specified"
    mock_fabric_connection.run.return_value = mock_result

    hpc = HPCConnection(host_alias="euler")

    with pytest.raises(RuntimeError) as exc_info:
        hpc.cancel_job("99999")

    assert "SSH command failed" in str(exc_info.value)


# ============================================================================
# JOB OUTPUT TESTS
# ============================================================================


@pytest.mark.unit
def test_get_job_output_success(mock_fabric_connection, tmp_path):
    """Test downloading job output files."""
    mock_fabric_connection.run.return_value = Mock(stdout="/home/user", failed=False)

    hpc = HPCConnection(host_alias="euler")
    hpc.get_job_output("12345", remote_dir="~/jobs", local_dir=str(tmp_path))

    # Verify get was called twice (for .out and .err files)
    assert mock_fabric_connection.get.call_count == 2


@pytest.mark.unit
def test_get_job_output_creates_local_dir(mock_fabric_connection, tmp_path):
    """Test that local directory is created if it doesn't exist."""
    local_dir = tmp_path / "new_output_dir"
    mock_fabric_connection.run.return_value = Mock(stdout="/home/user", failed=False)

    hpc = HPCConnection(host_alias="euler")
    hpc.get_job_output("12345", local_dir=str(local_dir))

    assert local_dir.exists()


# ============================================================================
# INTEGRATION TESTS
# ============================================================================


@pytest.mark.unit
def test_complete_job_workflow(mock_fabric_connection, temp_slurm_file, tmp_path):
    """Test complete workflow: submit, monitor, cancel, download."""

    # Create a generator that can be called multiple times
    def run_side_effect():
        responses = [
            Mock(stdout="/home/user", failed=False),  # home dir for submit
            Mock(stdout="", failed=False),  # mkdir
            Mock(stdout="Submitted batch job 12345\n", failed=False),  # sbatch
            Mock(stdout="12345 RUNNING test", failed=False),  # squeue
            Mock(stdout="", failed=False),  # scancel
            Mock(stdout="", failed=False),  # ls for .err files in get_job_output
            Mock(stdout="", failed=False),  # ls for .out files in get_job_output
        ]
        yield from responses

    response_gen = run_side_effect()
    mock_fabric_connection.run.side_effect = lambda *_args, **_kwargs: next(
        response_gen
    )

    hpc = HPCConnection(host_alias="euler")

    # Submit
    job_id = hpc.submit_job(str(temp_slurm_file))
    assert job_id == "12345"

    # Check status
    status = hpc.get_job_status(job_id)
    assert "RUNNING" in status

    # Cancel
    hpc.cancel_job(job_id)

    # Download outputs (will find no files, but should not error)
    hpc.get_job_output(job_id, local_dir=str(tmp_path))
    assert tmp_path.exists()


# ============================================================================
# AUTHENTICATION MODES
# ============================================================================


@pytest.mark.unit
def test_password_mode_connects_without_keys_or_agent():
    """Explicit credentials must not silently fall back to ~/.ssh keys."""
    with patch("src.tools.connection.Connection") as conn_cls:
        conn = HPCConnection(host="euler.ethz.ch", user="lab", password="pw", port=2222)

    conn_cls.assert_called_once_with(
        host="euler.ethz.ch",
        user="lab",
        port=2222,
        connect_kwargs={"password": "pw", "look_for_keys": False, "allow_agent": False},
    )
    assert conn.auth_mode == "password"
    assert conn.host_alias == "euler.ethz.ch"


@pytest.mark.unit
def test_a_failed_password_login_never_echoes_the_credentials():
    with (
        patch(
            "src.tools.connection.Connection",
            side_effect=OSError("auth failed for lab:s3cret-pw"),
        ),
        pytest.raises(RuntimeError) as excinfo,
    ):
        HPCConnection(host="euler.ethz.ch", user="lab", password="s3cret-pw")

    message = str(excinfo.value)
    assert "s3cret-pw" not in message
    assert message.startswith("SSH connection failed. Please verify:")


@pytest.mark.unit
def test_no_alias_and_no_credentials_is_a_configuration_error():
    with pytest.raises(RuntimeError, match="No HPC host configured"):
        HPCConnection(host_alias="")


@pytest.mark.unit
@pytest.mark.usefixtures("mock_fabric_connection")
def test_partial_credentials_fall_back_to_ssh_config():
    """A host without a password is not password mode."""
    conn = HPCConnection(host_alias="euler", host="euler.ethz.ch", user="lab")
    assert conn.auth_mode == "SSH config"


# ============================================================================
# THIN COMMAND WRAPPERS
# ============================================================================


@pytest.mark.unit
@pytest.mark.usefixtures("mock_fabric_connection")
@pytest.mark.parametrize(
    ("call", "command"),
    [
        (lambda c: c.get_remote_directory(), "pwd"),
        (lambda c: c.ensure_remote_dir("~/slurm_jobs"), "mkdir -p ~/slurm_jobs"),
        (lambda c: c.test_slurm_script("~/j.slurm"), "sbatch --test-only ~/j.slurm"),
        (lambda c: c.remove_remote_file("~/j.slurm"), "rm -f ~/j.slurm"),
        (lambda c: c.list_active_jobs(), "squeue -u $USER"),
        (lambda c: c.cancel_jobs(["11", "12"]), "scancel 11 12"),
    ],
)
def test_wrappers_run_the_expected_command(call, command):
    conn = HPCConnection(host_alias="euler")
    with patch.object(conn, "run_command", return_value="ok") as run:
        call(conn)
    run.assert_called_once_with(command)


@pytest.mark.unit
@pytest.mark.usefixtures("mock_fabric_connection")
def test_cancelling_no_jobs_runs_nothing():
    conn = HPCConnection(host_alias="euler")
    with patch.object(conn, "run_command") as run:
        conn.cancel_jobs([])
    run.assert_not_called()


@pytest.mark.unit
@pytest.mark.usefixtures("mock_fabric_connection")
def test_diagnostics_return_the_accounting_line_and_the_log_tails():
    conn = HPCConnection(host_alias="euler")
    with patch.object(
        conn,
        "run_command",
        side_effect=["FAILED|1:0", "Traceback ...\n----- STDOUT -----\n"],
    ) as run:
        sacct, logs = conn.get_job_diagnostics("77", remote_dir="~/jobs")

    assert sacct == "FAILED|1:0"
    assert logs.startswith("Traceback")
    sacct_cmd, logs_cmd = (c.args[0] for c in run.call_args_list)
    assert sacct_cmd.startswith("sacct -j 77 ")
    assert (
        "~/jobs/engiopt_*_77.err" in logs_cmd and "~/jobs/engiopt_*_77.out" in logs_cmd
    )


# ============================================================================
# FAILURE PATHS
# ============================================================================


@pytest.mark.unit
@pytest.mark.usefixtures("mock_fabric_connection")
def test_submit_reports_a_remote_directory_it_cannot_create(temp_slurm_file):
    conn = HPCConnection(host_alias="euler")
    with (
        patch.object(conn, "ensure_remote_dir", side_effect=RuntimeError("quota")),
        pytest.raises(
            RuntimeError, match="Failed to create remote directory ~/slurm_jobs"
        ),
    ):
        conn.submit_job(str(temp_slurm_file))


@pytest.mark.unit
@pytest.mark.usefixtures("mock_fabric_connection")
def test_submit_rejects_sbatch_output_without_a_job_id(temp_slurm_file):
    conn = HPCConnection(host_alias="euler")
    with (
        patch.object(conn, "ensure_remote_dir"),
        patch.object(conn, "put_file"),
        patch.object(
            conn, "run_command", return_value="sbatch: error: invalid partition"
        ),
        pytest.raises(RuntimeError, match="Could not parse job ID"),
    ):
        conn.submit_job(str(temp_slurm_file))


@pytest.mark.unit
@pytest.mark.usefixtures("mock_fabric_connection")
def test_submit_reports_progress_to_the_callback(temp_slurm_file):
    steps: list[str] = []
    conn = HPCConnection(
        host_alias="euler", progress_callback=lambda s, _m: steps.append(s)
    )
    with (
        patch.object(conn, "ensure_remote_dir"),
        patch.object(conn, "put_file"),
        patch.object(conn, "run_command", return_value="Submitted batch job 4242"),
    ):
        assert conn.submit_job(str(temp_slurm_file)) == "4242"

    assert steps[-1] == "complete"


@pytest.mark.unit
def test_close_swallows_a_socket_error(mock_fabric_connection):
    mock_fabric_connection.close.side_effect = OSError("already closed")
    HPCConnection(host_alias="euler").close()  # must not raise


@pytest.mark.unit
@pytest.mark.usefixtures("mock_fabric_connection")
def test_status_query_failure_is_returned_as_text():
    conn = HPCConnection(host_alias="euler")
    with patch.object(conn, "run_command", side_effect=RuntimeError("timeout")):
        assert conn.get_job_status("9") == "Error getting job status: timeout"


@pytest.mark.unit
@pytest.mark.usefixtures("mock_fabric_connection")
def test_final_state_is_empty_when_sacct_fails():
    conn = HPCConnection(host_alias="euler")
    with patch.object(conn, "run_command", side_effect=RuntimeError("sacct down")):
        assert conn.get_job_final_state("9") == ("", "")


@pytest.mark.unit
@pytest.mark.usefixtures("mock_fabric_connection")
def test_output_download_skips_missing_files_and_keeps_going(tmp_path, caplog):
    """A missing .out is normal; any other error is logged, and .err still downloads."""
    conn = HPCConnection(host_alias="euler")
    with (
        patch.object(
            conn,
            "run_command",
            side_effect=[
                RuntimeError("permission denied"),
                "~/slurm_jobs/engiopt_x_9.err",
            ],
        ),
        patch.object(conn, "get_file") as get_file,
    ):
        conn.get_job_output("9", local_dir=str(tmp_path / "out"))

    get_file.assert_called_once_with(
        "~/slurm_jobs/engiopt_x_9.err", str(tmp_path / "out" / "engiopt_x_9.err")
    )
    assert "Warning downloading .out files: permission denied" in caplog.text


@pytest.mark.unit
@pytest.mark.usefixtures("mock_fabric_connection")
def test_output_download_is_quiet_about_no_such_file(tmp_path, caplog):
    conn = HPCConnection(host_alias="euler")
    with patch.object(
        conn, "run_command", side_effect=RuntimeError("ls: No such file or directory")
    ):
        conn.get_job_output("9", local_dir=str(tmp_path))

    assert "Warning downloading" not in caplog.text
