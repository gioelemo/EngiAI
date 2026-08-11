"""
Tests for prusa_mcp_server/server.py module.

These tests cover the Prusa MCP server startup and configuration under MCP
Python SDK v2.
"""

import logging
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

from prusa_mcp_server.server import main

# ============================================================================
# MAIN FUNCTION TESTS
# ============================================================================


@pytest.fixture(autouse=True)
def _stub_mcp_sdk_boundary():
    """Stub ``mcp.server.transport_security`` for every test here.

    ``main()`` reaches across the mcp-SDK boundary at runtime to import
    ``TransportSecuritySettings``. These unit tests only care about ``main()``'s
    orchestration -- env to host/port, the arguments handed to ``sse_app()``,
    and the ``uvicorn.run`` call -- not SDK internals, and the real package was
    unresolvable under full-suite import state in CI.

    Under SDK v1 this stub also had to supply a real throwaway ``FastMCP``
    class, because server.py monkey-patched ``FastMCP.__init__`` to inject
    transport security and doing that to the real class corrupted pydantic's
    generic cache across tests. v2 accepts ``transport_security`` as a keyword
    on ``sse_app()``, so no patching happens any more and the stub is just the
    settings class.
    """
    fake_transport_security = types.ModuleType("mcp.server.transport_security")
    fake_transport_security.TransportSecuritySettings = MagicMock()  # type: ignore[attr-defined]

    # The parent stubs carry an empty __path__ purely to mark them as packages.
    # It is not needed for the import main() actually performs: the fully
    # qualified "mcp.server.transport_security" is already in sys.modules, so
    # the import short-circuits there and no parent __path__ is ever searched.
    # It matters only if someone later makes server.py import an mcp.server
    # submodule that is not stubbed here -- without it that fails with the
    # misleading "'mcp.server' is not a package" rather than a plain
    # "No module named ...", which points at the wrong problem.
    mcp_stub = types.ModuleType("mcp")
    mcp_stub.__path__ = []  # type: ignore[attr-defined]
    mcp_server_stub = types.ModuleType("mcp.server")
    mcp_server_stub.__path__ = []  # type: ignore[attr-defined]

    stub_modules = {
        "mcp": mcp_stub,
        "mcp.server": mcp_server_stub,
        "mcp.server.transport_security": fake_transport_security,
    }
    with patch.dict(sys.modules, stub_modules):
        yield


def _fake_prusa_mcp():
    """A stand-in for the pip-installed prusa_mcp package.

    ``sse_app`` is a plain MagicMock because in v2 it is always a method on
    MCPServer -- v1's "the attribute might be an app or a factory" ambiguity is
    gone, so there is no longer a callable/non-callable branch to cover.
    """
    fake_mcp = MagicMock()
    fake_mcp.sse_app = MagicMock(return_value=MagicMock())
    return fake_mcp, {
        "prusa_mcp": MagicMock(),
        "prusa_mcp.server": MagicMock(mcp=fake_mcp),
    }


@pytest.mark.unit
def test_main_starts_server(monkeypatch):
    """Test that main starts the SSE server with uvicorn."""
    monkeypatch.setenv("PRUSA_MCP_HOST", "127.0.0.1")
    monkeypatch.setenv("PRUSA_MCP_PORT", "8765")

    fake_mcp, modules = _fake_prusa_mcp()

    with (
        patch("prusa_mcp_server.server.uvicorn.run") as mock_run,
        patch.dict("sys.modules", modules),
    ):
        main()

    mock_run.assert_called_once()
    call_kwargs = mock_run.call_args[1]
    assert call_kwargs["host"] == "127.0.0.1"
    assert call_kwargs["port"] == 8765
    # The app handed to uvicorn is what sse_app() returned.
    assert mock_run.call_args[0][0] is fake_mcp.sse_app.return_value


def _allowed_hosts_from_last_call():
    """The allowed_hosts list handed to TransportSecuritySettings."""
    settings_cls = sys.modules[
        "mcp.server.transport_security"
    ].TransportSecuritySettings
    return settings_cls.call_args[1]["allowed_hosts"]


@pytest.mark.unit
def test_main_passes_transport_security(monkeypatch):
    """Every default host must be allowed in BOTH bare and port-qualified form.

    Regression guard. The SDK matches allowed_hosts against the Host header
    exactly, so "localhost" and "localhost:8765" are different entries. The
    original list carried the bare names plus a single hard-coded
    "prusa-mcp-server:8765", which meant a request to http://localhost:8765/sse
    -- sending "Host: localhost:8765" -- was answered 421 Misdirected Request.

    Asserting only the bare names would NOT catch that: they were present in
    the broken list too.
    """
    monkeypatch.delenv("MCP_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("PRUSA_MCP_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("PRUSA_MCP_PORT", "8765")
    fake_mcp, modules = _fake_prusa_mcp()

    with (
        patch("prusa_mcp_server.server.uvicorn.run"),
        patch.dict("sys.modules", modules),
    ):
        main()

    fake_mcp.sse_app.assert_called_once()
    assert "transport_security" in fake_mcp.sse_app.call_args[1]

    allowed = _allowed_hosts_from_last_call()
    for name in ("localhost", "127.0.0.1", "prusa-mcp-server"):
        assert name in allowed, f"bare {name!r} missing"
        assert f"{name}:8765" in allowed, (
            f"port-qualified {name}:8765 missing -- this is the 421 regression"
        )


@pytest.mark.unit
def test_allowed_hosts_follow_the_configured_port(monkeypatch):
    """The port-qualified entries track PRUSA_MCP_PORT rather than a literal.

    The original list hard-coded ":8765", so running on any other port left the
    port-qualified forms pointing at the wrong one.
    """
    monkeypatch.delenv("MCP_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("PRUSA_MCP_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("PRUSA_MCP_PORT", "9100")
    _, modules = _fake_prusa_mcp()

    with (
        patch("prusa_mcp_server.server.uvicorn.run"),
        patch.dict("sys.modules", modules),
    ):
        main()

    allowed = _allowed_hosts_from_last_call()
    assert "prusa-mcp-server:9100" in allowed
    assert "localhost:9100" in allowed
    assert not any(h.endswith(":8765") for h in allowed), (
        f"stale hard-coded port leaked into {allowed}"
    )


def _run_main_and_get_allowed_hosts():
    """Run main() against a stubbed SDK and return the allowlist it configured."""
    _, modules = _fake_prusa_mcp()
    with (
        patch("prusa_mcp_server.server.uvicorn.run"),
        patch.dict("sys.modules", modules),
    ):
        main()
    settings_cls = sys.modules[
        "mcp.server.transport_security"
    ].TransportSecuritySettings
    return settings_cls.call_args[1]["allowed_hosts"]


@pytest.mark.unit
def test_main_allowed_hosts_override(monkeypatch):
    """PRUSA_MCP_ALLOWED_HOSTS replaces the defaults and tolerates loose spacing."""
    monkeypatch.delenv("MCP_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("PRUSA_MCP_ALLOWED_HOSTS", " example.internal , 10.0.0.5:8765 ,")

    assert _run_main_and_get_allowed_hosts() == ["example.internal", "10.0.0.5:8765"]


@pytest.mark.unit
def test_legacy_allowed_hosts_var_still_works(monkeypatch):
    """An existing .env carrying the old name must keep working."""
    monkeypatch.delenv("PRUSA_MCP_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("MCP_ALLOWED_HOSTS", "legacy.internal")

    assert _run_main_and_get_allowed_hosts() == ["legacy.internal"]


@pytest.mark.unit
def test_legacy_allowed_hosts_var_warns(monkeypatch, caplog):
    """...and says why it should be renamed, since it collides across servers."""
    monkeypatch.delenv("PRUSA_MCP_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("MCP_ALLOWED_HOSTS", "legacy.internal")

    with caplog.at_level(logging.WARNING, logger="prusa_mcp_server.server"):
        _run_main_and_get_allowed_hosts()

    assert "PRUSA_MCP_ALLOWED_HOSTS" in caplog.text
    assert "deprecated" in caplog.text.lower()


@pytest.mark.unit
def test_server_specific_var_wins_over_legacy(monkeypatch):
    """Both set: the namespaced one wins, so a stale global cannot override it."""
    monkeypatch.setenv("MCP_ALLOWED_HOSTS", "legacy.internal")
    monkeypatch.setenv("PRUSA_MCP_ALLOWED_HOSTS", "specific.internal")

    assert _run_main_and_get_allowed_hosts() == ["specific.internal"]


@pytest.mark.unit
def test_namespaced_var_alone_does_not_warn(monkeypatch, caplog):
    """The deprecation notice must be specific to the legacy name.

    Guards against someone later hoisting the warning out of its branch, which
    would train people to ignore it.
    """
    monkeypatch.delenv("MCP_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("PRUSA_MCP_ALLOWED_HOSTS", "specific.internal")

    with caplog.at_level(logging.WARNING, logger="prusa_mcp_server.server"):
        _run_main_and_get_allowed_hosts()

    assert "deprecated" not in caplog.text.lower()


@pytest.mark.unit
@pytest.mark.parametrize("blank", ["", "   ", ",", " , ,"])
def test_blank_allowed_hosts_override_falls_back_to_defaults(monkeypatch, blank):
    """A value that parses to no entries is not an allowlist of nothing.

    The SDK's _validate_host returns False for every host when allowed_hosts is
    empty, so passing [] through would make the server answer 421 to everything
    -- including its own healthcheck. A trailing comma left behind while editing
    a list down to one entry is an ordinary way to produce this.
    """
    monkeypatch.delenv("MCP_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("PRUSA_MCP_ALLOWED_HOSTS", blank)
    monkeypatch.setenv("PRUSA_MCP_PORT", "8765")

    assert "prusa-mcp-server:8765" in _run_main_and_get_allowed_hosts()


@pytest.mark.unit
def test_blank_namespaced_var_does_not_discard_a_set_legacy_var(monkeypatch):
    """A half-done migration must not silently drop the configured allowlist.

    Adding the new name blank while the old one is still populated is exactly
    what the documented migration path produces. Treating "set but empty" as an
    override would fall back to the defaults -- narrower than what the user
    configured -- and log nothing pointing at the cause, so their host would
    start answering 421 for no visible reason.
    """
    monkeypatch.setenv("MCP_ALLOWED_HOSTS", "my-host.local,my-host.local:8765")
    monkeypatch.setenv("PRUSA_MCP_ALLOWED_HOSTS", "")

    assert _run_main_and_get_allowed_hosts() == [
        "my-host.local",
        "my-host.local:8765",
    ]


@pytest.mark.unit
def test_main_default_host_and_port(monkeypatch):
    """Test main uses default host and port when not set."""
    monkeypatch.delenv("PRUSA_MCP_HOST", raising=False)
    monkeypatch.delenv("PRUSA_MCP_PORT", raising=False)

    _, modules = _fake_prusa_mcp()

    with (
        patch("prusa_mcp_server.server.uvicorn.run") as mock_run,
        patch.dict("sys.modules", modules),
    ):
        main()

    call_kwargs = mock_run.call_args[1]
    assert call_kwargs["host"] == "0.0.0.0"
    assert call_kwargs["port"] == 8000


@pytest.mark.unit
def test_main_logs_info(monkeypatch, caplog):
    """Test that main logs information messages."""
    import logging

    monkeypatch.setenv("PRUSA_MCP_HOST", "0.0.0.0")
    monkeypatch.setenv("PRUSA_MCP_PORT", "8765")

    _, modules = _fake_prusa_mcp()

    with (
        patch("prusa_mcp_server.server.uvicorn.run"),
        patch.dict("sys.modules", modules),
        caplog.at_level(logging.INFO),
    ):
        main()

    assert any("SSE" in record.message for record in caplog.records)
    assert any("allowed hosts" in record.message for record in caplog.records)
