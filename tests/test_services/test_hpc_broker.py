"""Unit tests for the native Euler broker policy and structured operations."""

from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest

from hpc_broker import (
    BrokerConfig,
    BrokerError,
    HPCBroker,
    SlurmLimits,
    SlurmPolicy,
    SSHEndpoint,
    _normalise_remote_path,
)


def _script(*directives: str) -> bytes:
    lines = [
        "#!/bin/bash",
        *(f"#SBATCH {item}" for item in directives),
        "python train.py",
    ]
    return ("\n".join(lines) + "\n").encode()


@pytest.mark.unit
def test_slurm_policy_accepts_bounded_job():
    resources = SlurmPolicy(SlurmLimits()).validate(
        _script(
            "--time=00:45:00",
            "--ntasks=1",
            "--cpus-per-task=4",
            "--mem-per-cpu=7GB",
            "--gpus=rtx_4090:1",
            "--output=job_%j.out",
        )
    )
    assert resources == {
        "cpus": 4,
        "gpus": 1,
        "memory_gb": 28,
        "time_seconds": 2700,
        "array_tasks": 1,
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("directive", "message"),
    [
        ("--cpus-per-task=17", "17 CPUs"),
        ("--gpus=rtx_4090:3", "3 GPUs"),
        ("--mem=300GB", "300 GB"),
        ("--time=25:00:00", "90000 seconds"),
        ("--array=1-17", "17 tasks"),
    ],
)
def test_slurm_policy_rejects_resource_overruns(directive, message):
    with pytest.raises(BrokerError, match=message):
        SlurmPolicy(SlurmLimits()).validate(_script(directive))


@pytest.mark.unit
def test_slurm_policy_rejects_account_override():
    with pytest.raises(BrokerError, match="--account"):
        SlurmPolicy(SlurmLimits()).validate(_script("--account=other-project"))


@pytest.mark.unit
def test_slurm_policy_rejects_unparsed_or_unknown_directives():
    policy = SlurmPolicy(SlurmLimits())
    with pytest.raises(BrokerError, match="explicit"):
        policy.validate(_script("-c 64"))
    with pytest.raises(BrokerError, match="Unsupported"):
        policy.validate(_script("--nodes=50"))


@pytest.mark.unit
@pytest.mark.parametrize(
    "directive",
    ["--mem=0", "--time=0", "--gres=license:100"],
)
def test_slurm_policy_rejects_special_unbounded_or_non_gpu_requests(directive):
    with pytest.raises(BrokerError):
        SlurmPolicy(SlurmLimits()).validate(_script(directive))


@pytest.mark.unit
def test_remote_paths_are_confined_to_configured_roots():
    roots = ("~/slurm_jobs", "~/training_scripts")
    assert (
        _normalise_remote_path("~/slurm_jobs/a.slurm", roots) == "~/slurm_jobs/a.slurm"
    )
    with pytest.raises(BrokerError, match="outside"):
        _normalise_remote_path("~/other/a.slurm", roots)
    with pytest.raises(BrokerError, match="invalid"):
        _normalise_remote_path("~/slurm_jobs/../secret", roots)


@pytest.fixture
def broker(tmp_path: Path) -> HPCBroker:
    identity = tmp_path / "id"
    known_hosts = tmp_path / "known_hosts"
    token = tmp_path / "token"
    for path in (identity, known_hosts):
        path.write_text("test", encoding="utf-8")
    token.write_text("x" * 64, encoding="utf-8")
    config = BrokerConfig(
        username="technical",
        identity_file=identity,
        known_hosts_file=known_hosts,
        token_file=token,
        audit_log=tmp_path / "audit.jsonl",
        endpoints=(SSHEndpoint("euler.example"),),
        allowed_remote_roots=(
            "~/slurm_jobs",
            "~/training_scripts",
            "~/.engiai_slurm_validate",
        ),
        limits=SlurmLimits(),
    )
    runner = Mock()
    runner.run.side_effect = ["", "", "Submitted batch job 12345"]
    return HPCBroker(config, runner=runner)


@pytest.mark.unit
def test_submit_validates_uploads_and_audits(broker: HPCBroker):
    job_id, resources = broker.submit(
        "job.slurm",
        "~/slurm_jobs",
        _script("--time=00:10:00", "--cpus-per-task=2", "--gpus=1"),
    )
    assert job_id == "12345"
    assert resources["gpus"] == 1
    runner = cast(Any, broker.runner)
    runner.upload.assert_called_once()
    audit = broker.config.audit_log.read_text(encoding="utf-8")
    assert '"operation":"submit_job"' in audit
    assert '"job_id":"12345"' in audit


@pytest.mark.unit
def test_submit_enforces_active_job_limit(broker: HPCBroker):
    runner = cast(Any, broker.runner)
    runner.run.side_effect = ["1\n2\n3\n4"]
    with pytest.raises(BrokerError, match="already has 4 active jobs"):
        broker.submit("job.slurm", "~/slurm_jobs", _script("--time=00:10:00"))
    runner.upload.assert_not_called()
