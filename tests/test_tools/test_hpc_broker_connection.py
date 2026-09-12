"""Tests for the app-side client of the native Euler broker."""

import base64
from unittest.mock import Mock, patch

import pytest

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
