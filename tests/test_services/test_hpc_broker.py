"""Unit tests for the native Euler broker policy and structured operations."""

import base64
import json
import threading
from http import HTTPStatus
from http.client import HTTPConnection
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest
from hpc_broker import (
    BrokerConfig,
    BrokerError,
    BrokerHTTPServer,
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
        ("--mem-per-cpu=300GB", "300 GB"),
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
    ["--mem=1GB", "--mem-per-cpu=0", "--time=0", "--gres=license:100"],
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


@pytest.fixture
def broker_server(broker: HPCBroker):
    server = BrokerHTTPServer(("127.0.0.1", 0), broker)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def _post_json(
    server: BrokerHTTPServer,
    path: str,
    payload: dict[str, Any],
    *,
    token: str | None = None,
) -> tuple[int, dict[str, Any]]:
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    connection.request("POST", path, json.dumps(payload), headers)
    response = connection.getresponse()
    status = response.status
    body = json.loads(response.read())
    connection.close()
    return status, body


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


@pytest.mark.unit
def test_submit_removes_uploaded_script_when_sbatch_rejects(broker: HPCBroker):
    runner = cast(Any, broker.runner)
    runner.run.side_effect = [
        "",
        "",
        BrokerError("sbatch rejected", HTTPStatus.BAD_GATEWAY),
        "",
    ]

    with pytest.raises(BrokerError, match="sbatch rejected"):
        broker.submit("job.slurm", "~/slurm_jobs", _script("--time=00:10:00"))

    assert runner.run.call_args_list[-1].args[0].startswith("rm -f -- ")
    audit = broker.config.audit_log.read_text(encoding="utf-8")
    assert '"operation":"remove_file"' in audit


@pytest.mark.unit
def test_http_rejections_are_audited_without_exposing_token(
    broker: HPCBroker, broker_server: BrokerHTTPServer
):
    status, body = _post_json(broker_server, "/v1/test", {})
    assert status == HTTPStatus.UNAUTHORIZED
    assert body == {"error": "Unauthorised"}

    status, body = _post_json(
        broker_server,
        "/v1/jobs/submit",
        {
            "filename": "job.slurm",
            "remote_dir": "~/slurm_jobs",
            "content_base64": base64.b64encode(_script("--mem=1GB")).decode(),
        },
        token=broker.token,
    )
    assert status == HTTPStatus.BAD_REQUEST
    assert "Unsupported SLURM directive" in body["error"]

    audit_text = broker.config.audit_log.read_text(encoding="utf-8")
    events = [json.loads(line) for line in audit_text.splitlines()]
    rejections = [event for event in events if event["operation"] == "request_rejected"]
    assert [event["status"] for event in rejections] == [401, 400]
    assert rejections[1]["path"] == "/v1/jobs/submit"
    assert broker.token not in audit_text
