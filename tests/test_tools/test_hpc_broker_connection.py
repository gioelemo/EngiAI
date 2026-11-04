"""Tests for the app-side client of the native Euler broker."""

import base64
from unittest.mock import Mock, patch

import pytest
import requests

from src.tools.connection import HPCBrokerConnection


@pytest.fixture
def connection() -> HPCBrokerConnection:
    return HPCBrokerConnection("http://host.docker.internal:8780", "x" * 64)


def _response(data: dict, status_error: Exception | None = None) -> Mock:
    response = Mock()
    response.json.return_value = data
    if status_error:
        response.raise_for_status.side_effect = status_error
    return response


@pytest.mark.unit
def test_broker_client_authenticates_connection_test(connection):
    with patch("src.tools.connection.requests.post") as post:
        post.return_value = _response({"remote_directory": "/cluster/home/user"})
        assert connection.get_remote_directory() == "/cluster/home/user"

    _, kwargs = post.call_args
    assert kwargs["headers"] == {"Authorization": f"Bearer {'x' * 64}"}
    assert post.call_args.args[0].endswith("/v1/test")


@pytest.mark.unit
def test_broker_client_uploads_file_as_base64(connection, tmp_path):
    source = tmp_path / "candidate.py"
    source.write_bytes(b"print('ok')\n")
    with patch("src.tools.connection.requests.post") as post:
        post.return_value = _response({"success": True})
        connection.put_file(str(source), "~/training_scripts/candidate.py")

    payload = post.call_args.kwargs["json"]
    assert base64.b64decode(payload["content_base64"]) == source.read_bytes()
    assert payload["remote_path"] == "~/training_scripts/candidate.py"


@pytest.mark.unit
def test_broker_client_downloads_outputs(connection, tmp_path):
    content = b"training complete\n"
    with patch("src.tools.connection.requests.post") as post:
        post.return_value = _response(
            {
                "files": [
                    {
                        "name": "engiopt_test_123.out",
                        "content_base64": base64.b64encode(content).decode(),
                    }
                ]
            }
        )
        connection.get_job_output("123", local_dir=str(tmp_path))

    assert (tmp_path / "engiopt_test_123.out").read_bytes() == content


@pytest.mark.unit
def test_broker_client_surfaces_sanitised_broker_error(connection):
    import requests

    failed_response = _response({"error": "resource ceiling exceeded"})
    error = requests.HTTPError(response=failed_response)
    failed_response.raise_for_status.side_effect = error
    with patch("src.tools.connection.requests.post", return_value=failed_response):
        with pytest.raises(RuntimeError, match="resource ceiling exceeded"):
            connection.get_remote_directory()


@pytest.mark.unit
def test_broker_requires_a_url_and_a_token():
    with pytest.raises(RuntimeError, match="URL and token are required"):
        HPCBrokerConnection("", "x" * 64)
    with pytest.raises(RuntimeError, match="URL and token are required"):
        HPCBrokerConnection("http://broker:8780", "")


@pytest.mark.unit
def test_broker_url_trailing_slash_and_default_alias():
    conn = HPCBrokerConnection("http://broker:8780/", "t", host_alias="")
    assert conn.base_url == "http://broker:8780"
    assert conn.host_alias == "euler"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("call", "path", "payload", "reply", "expected"),
    [
        (
            lambda c: c.ensure_remote_dir("~/j"),
            "/v1/directories",
            {"remote_dir": "~/j"},
            {},
            None,
        ),
        (
            lambda c: c.test_slurm_script("~/j.slurm"),
            "/v1/slurm/validate",
            {"remote_path": "~/j.slurm"},
            {"output": "sbatch: Job 1 to start"},
            "sbatch: Job 1 to start",
        ),
        (
            lambda c: c.remove_remote_file("~/x"),
            "/v1/files/remove",
            {"remote_path": "~/x"},
            {},
            None,
        ),
        (
            lambda c: c.get_job_status("5"),
            "/v1/jobs/5/status",
            {},
            {"output": "R"},
            "R",
        ),
        (
            lambda c: c.get_job_final_state("5"),
            "/v1/jobs/5/final",
            {},
            {"state": "COMPLETED", "exit_code": "0:0"},
            ("COMPLETED", "0:0"),
        ),
        (lambda c: c.get_job_final_state("5"), "/v1/jobs/5/final", {}, {}, ("", "")),
        (lambda c: c.cancel_job("5"), "/v1/jobs/cancel", {"job_ids": ["5"]}, {}, None),
        (
            lambda c: c.list_active_jobs(),
            "/v1/jobs/active",
            {},
            {"output": "none"},
            "none",
        ),
        (
            lambda c: c.get_job_diagnostics("5", "~/j"),
            "/v1/jobs/5/diagnostics",
            {"remote_dir": "~/j"},
            {"sacct": "FAILED|1:0", "logs": "boom"},
            ("FAILED|1:0", "boom"),
        ),
    ],
)
def test_broker_endpoints(connection, call, path, payload, reply, expected):
    with patch("src.tools.connection.requests.post") as post:
        post.return_value = _response(reply)
        assert call(connection) == expected

    assert post.call_args.args[0] == f"http://host.docker.internal:8780{path}"
    assert post.call_args.kwargs["json"] == payload


@pytest.mark.unit
def test_broker_submit_sends_the_script_and_reports_progress(tmp_path):
    script = tmp_path / "train.slurm"
    script.write_text("#!/bin/bash\n")
    steps: list[str] = []
    conn = HPCBrokerConnection(
        "http://broker:8780", "t", progress_callback=lambda s, _m: steps.append(s)
    )
    with patch("src.tools.connection.requests.post") as post:
        post.return_value = _response({"job_id": 4242})
        assert conn.submit_job(str(script), remote_dir="~/jobs") == "4242"

    payload = post.call_args.kwargs["json"]
    assert payload["filename"] == "train.slurm"
    assert payload["remote_dir"] == "~/jobs"
    assert base64.b64decode(payload["content_base64"]) == b"#!/bin/bash\n"
    assert steps == ["transfer", "complete"]


@pytest.mark.unit
def test_broker_refuses_local_files_that_do_not_exist(connection, tmp_path):
    with pytest.raises(FileNotFoundError):
        connection.submit_job(str(tmp_path / "nope.slurm"))
    with pytest.raises(FileNotFoundError):
        connection.put_file(str(tmp_path / "nope.py"), "~/x.py")


@pytest.mark.unit
def test_broker_download_writes_the_decoded_file(connection, tmp_path):
    with patch("src.tools.connection.requests.post") as post:
        post.return_value = _response(
            {"content_base64": base64.b64encode(b"hi").decode()}
        )
        connection.get_file("~/a.txt", str(tmp_path / "nested" / "a.txt"))

    assert (tmp_path / "nested" / "a.txt").read_bytes() == b"hi"


@pytest.mark.unit
@pytest.mark.parametrize("reply", [{}, {"content_base64": "not base64!"}])
def test_broker_download_rejects_bad_content(connection, tmp_path, reply):
    with patch("src.tools.connection.requests.post") as post:
        post.return_value = _response(reply)
        with pytest.raises(RuntimeError, match="invalid file content"):
            connection.get_file("~/a.txt", str(tmp_path / "a.txt"))


@pytest.mark.unit
def test_broker_job_outputs_cannot_write_outside_the_output_folder(
    connection, tmp_path
):
    """A file name is reduced to its base name, so ../ cannot escape."""
    files = [
        {
            "name": "../../etc/evil.out",
            "content_base64": base64.b64encode(b"x").decode(),
        }
    ]
    with patch("src.tools.connection.requests.post") as post:
        post.return_value = _response({"files": files})
        connection.get_job_output("5", local_dir=str(tmp_path / "out"))

    assert (tmp_path / "out" / "evil.out").read_bytes() == b"x"
    assert not (tmp_path / "etc").exists()


@pytest.mark.unit
def test_broker_invalid_json_is_a_clear_error(connection):
    response = Mock()
    response.json.side_effect = ValueError("no json")
    with patch("src.tools.connection.requests.post", return_value=response):
        with pytest.raises(RuntimeError, match="invalid JSON"):
            connection.get_remote_directory()


@pytest.mark.unit
def test_broker_non_object_reply_is_rejected(connection):
    with patch(
        "src.tools.connection.requests.post", return_value=_response(["a", "b"])
    ):
        with pytest.raises(TypeError, match="invalid response"):
            connection.get_remote_directory()


@pytest.mark.unit
def test_broker_error_without_json_body_uses_the_text_tail(connection):
    response = Mock(text="x" * 600 + "gateway timeout")
    response.json.side_effect = ValueError("html page")
    error = requests.HTTPError(response=response)
    with patch(
        "src.tools.connection.requests.post",
        return_value=_response({}, status_error=error),
    ):
        with pytest.raises(RuntimeError) as excinfo:
            connection.get_remote_directory()

    message = str(excinfo.value)
    assert message.endswith("gateway timeout")
    assert len(message) < 600  # only the last 500 characters of the body


@pytest.mark.unit
def test_broker_unreachable_names_the_error_type(connection):
    with patch(
        "src.tools.connection.requests.post",
        side_effect=requests.ConnectionError(),
    ):
        with pytest.raises(
            RuntimeError, match="HPC broker request failed: ConnectionError"
        ):
            connection.get_remote_directory()


@pytest.mark.unit
def test_broker_close_is_a_no_op(connection):
    connection.close()
