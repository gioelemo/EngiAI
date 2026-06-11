"""
Tests for prusa_mcp_server/server.py module.

These tests cover the Prusa MCP server startup and configuration.
"""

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
    """Stub the ``mcp.server.fastmcp.server`` import chain for every test here.

    ``main()`` reaches across the mcp-SDK boundary at runtime: it imports
    ``TransportSecuritySettings`` + ``FastMCP`` from
    ``mcp.server.fastmcp.server`` AND reassigns ``FastMCP.__init__`` on the
    real class (server.py monkeypatches it to inject transport security).
    These unit tests only care about ``main()``'s orchestration (env -> host/
    port, sse_app factory handling, the ``uvicorn.run`` call), not the mcp SDK
    internals -- so without this stub the tests were neither hermetic nor
    isolated:

    * **CI**: the real ``mcp.server.fastmcp`` was unresolvable under full-suite
      import state -> ``ModuleNotFoundError``.
    * **Locally**: each ``main()`` mutated the real ``FastMCP.__init__`` and
      re-triggered pydantic generic-model construction; repeated across the
      four tests it corrupted pydantic's generic cache (first test passed,
      the rest raised ``KeyError`` in ``pydantic._internal._generics``).

    Injecting a fake module chain into ``sys.modules`` makes ``main()`` resolve
    the SDK entirely from the stub -- the real package is never imported and
    its global ``FastMCP.__init__`` is never touched. ``FastMCP`` is a real
    throwaway class (not a ``MagicMock``) so server.py's
    ``FastMCPClass.__init__ = patched_init`` reassignment behaves like it does
    against the real class, scoped to a fresh per-test class object.
    """

    class _FakeFastMCP:
        def __init__(self, *args, **kwargs):
            pass

    fake_server = types.ModuleType("mcp.server.fastmcp.server")
    fake_server.FastMCP = _FakeFastMCP  # type: ignore[attr-defined]
    fake_server.TransportSecuritySettings = MagicMock()  # type: ignore[attr-defined]

    # Stub the full parent chain so the dotted ``from`` import resolves from
    # sys.modules without importing the real (CI-absent / ABI-fragile) SDK.
    stub_modules = {
        "mcp": types.ModuleType("mcp"),
        "mcp.server": types.ModuleType("mcp.server"),
        "mcp.server.fastmcp": types.ModuleType("mcp.server.fastmcp"),
        "mcp.server.fastmcp.server": fake_server,
    }
    with patch.dict(sys.modules, stub_modules):
        yield


@pytest.mark.unit
def test_main_starts_server(monkeypatch):
    """Test that main starts the SSE server with uvicorn."""
    monkeypatch.setenv("PRUSA_MCP_HOST", "127.0.0.1")
    monkeypatch.setenv("PRUSA_MCP_PORT", "8765")

    fake_mcp = MagicMock()
    fake_mcp.sse_app = MagicMock()  # non-callable → used directly

    with (
        patch("prusa_mcp_server.server.uvicorn.run") as mock_run,
        patch.dict(
            "sys.modules",
            {"prusa_mcp": MagicMock(), "prusa_mcp.server": MagicMock(mcp=fake_mcp)},
        ),
    ):
        main()

        mock_run.assert_called_once()
        call_kwargs = mock_run.call_args
        assert call_kwargs[1]["host"] == "127.0.0.1"
        assert call_kwargs[1]["port"] == 8765


@pytest.mark.unit
def test_main_calls_app_factory(monkeypatch):
    """Test that main calls app factory if sse_app is callable."""
    monkeypatch.setenv("PRUSA_MCP_HOST", "0.0.0.0")
    monkeypatch.setenv("PRUSA_MCP_PORT", "8765")

    fake_app = MagicMock()
    fake_mcp = MagicMock()
    fake_mcp.sse_app = MagicMock(return_value=fake_app)  # callable → factory

    with (
        patch("prusa_mcp_server.server.uvicorn.run") as mock_run,
        patch.dict(
            "sys.modules",
            {"prusa_mcp": MagicMock(), "prusa_mcp.server": MagicMock(mcp=fake_mcp)},
        ),
    ):
        main()

        mock_run.assert_called_once()


@pytest.mark.unit
def test_main_default_host_and_port(monkeypatch):
    """Test main uses default host and port when not set."""
    monkeypatch.delenv("PRUSA_MCP_HOST", raising=False)
    monkeypatch.delenv("PRUSA_MCP_PORT", raising=False)

    fake_mcp = MagicMock()
    fake_mcp.sse_app = object()  # non-callable

    with (
        patch("prusa_mcp_server.server.uvicorn.run") as mock_run,
        patch.dict(
            "sys.modules",
            {"prusa_mcp": MagicMock(), "prusa_mcp.server": MagicMock(mcp=fake_mcp)},
        ),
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

    fake_mcp = MagicMock()
    fake_mcp.sse_app = object()

    with (
        patch("prusa_mcp_server.server.uvicorn.run"),
        patch.dict(
            "sys.modules",
            {"prusa_mcp": MagicMock(), "prusa_mcp.server": MagicMock(mcp=fake_mcp)},
        ),
        caplog.at_level(logging.INFO),
    ):
        main()

    assert any(
        "Starting" in record.message or "Running" in record.message
        for record in caplog.records
    )
