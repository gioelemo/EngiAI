"""Tests for the canvas server's env handling and tool registration.

The SDK boundary is stubbed the same way ``tests/test_prusa_mcp/test_server.py``
does it: these care about main()'s orchestration -- env to host/port, what is
handed to sse_app(), the allowlist -- not SDK internals.
"""

import sys
import types
from unittest.mock import MagicMock, patch

import pytest

from excalidraw_mcp_server.scene import SceneStore
from excalidraw_mcp_server.server import (
    DEFAULT_ALLOWED_HOST_NAMES,
    _allowed_hosts,
    _default_allowed_hosts,
    main,
)


@pytest.fixture(autouse=True)
def _stub_mcp_sdk_boundary():
    """Stub the SDK modules main() imports at call time."""
    transport_security = types.ModuleType("mcp.server.transport_security")
    transport_security.TransportSecuritySettings = MagicMock()  # type: ignore[attr-defined]

    mcpserver = types.ModuleType("mcp.server.mcpserver")
    fake_server = MagicMock()
    fake_server.sse_app = MagicMock(return_value=MagicMock())
    mcpserver.MCPServer = MagicMock(return_value=fake_server)  # type: ignore[attr-defined]

    # .tool() records what it decorates and hands the function back unchanged,
    # so registration neither mangles the tool bodies nor hides their names.
    fake_server.registered = []

    def fake_tool(*_args, **_kwargs):
        def decorate(fn):
            fake_server.registered.append(fn.__name__)
            return fn

        return decorate

    fake_server.tool = fake_tool

    mcp_stub = types.ModuleType("mcp")
    mcp_stub.__path__ = []  # type: ignore[attr-defined]
    mcp_server_stub = types.ModuleType("mcp.server")
    mcp_server_stub.__path__ = []  # type: ignore[attr-defined]

    with patch.dict(
        sys.modules,
        {
            "mcp": mcp_stub,
            "mcp.server": mcp_server_stub,
            "mcp.server.transport_security": transport_security,
            "mcp.server.mcpserver": mcpserver,
        },
    ):
        yield fake_server


def _allowed_hosts_from_last_call():
    settings = sys.modules["mcp.server.transport_security"].TransportSecuritySettings
    return settings.call_args[1]["allowed_hosts"]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        "CANVAS_MCP_ALLOWED_HOSTS",
        "CANVAS_MCP_HOST",
        "CANVAS_MCP_PORT",
        "CANVAS_STATE_DIR",
    ):
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------
# allowlist
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_defaults_cover_bare_and_port_qualified_forms():
    """The SDK matches the Host header exactly, so both forms are needed.

    A request to http://localhost:8766/sse sends "Host: localhost:8766" and is
    answered 421 if only "localhost" is listed.
    """
    allowed = _allowed_hosts(8766)
    for name in DEFAULT_ALLOWED_HOST_NAMES:
        assert name in allowed
        assert f"{name}:8766" in allowed


@pytest.mark.unit
def test_the_compose_service_name_is_allowed_by_default():
    """Without this the chatbot container cannot reach the server at all."""
    assert "excalidraw-mcp-server" in _allowed_hosts(8766)


@pytest.mark.unit
def test_port_qualified_entries_track_the_configured_port():
    allowed = _allowed_hosts(9999)
    assert "excalidraw-mcp-server:9999" in allowed
    assert not any(h.endswith(":8766") for h in allowed)


@pytest.mark.unit
def test_override_replaces_the_defaults_and_tolerates_spacing(monkeypatch):
    monkeypatch.setenv("CANVAS_MCP_ALLOWED_HOSTS", " canvas.internal , 10.0.0.5:8766 ,")
    assert _allowed_hosts(8766) == ["canvas.internal", "10.0.0.5:8766"]


@pytest.mark.unit
@pytest.mark.parametrize("blank", ["", "   ", ",", " , ,"])
def test_a_blank_override_falls_back_to_defaults(monkeypatch, blank):
    """An empty allowlist denies every host, including the healthcheck."""
    monkeypatch.setenv("CANVAS_MCP_ALLOWED_HOSTS", blank)
    assert "excalidraw-mcp-server:8766" in _allowed_hosts(8766)


@pytest.mark.unit
def test_the_legacy_shared_var_is_ignored(monkeypatch):
    """MCP_ALLOWED_HOSTS is deliberately NOT read here.

    Compose loads the whole .env into every service, so honouring it would mean
    one value applied to both this server and the Prusa one, each rejecting the
    other's hostname with 421 -- the collision this server's arrival forced a
    fix for.
    """
    monkeypatch.setenv("MCP_ALLOWED_HOSTS", "prusa-only.internal")

    allowed = _allowed_hosts(8766)
    assert "prusa-only.internal" not in allowed
    assert allowed == _default_allowed_hosts(8766)


# --------------------------------------------------------------------------
# main() orchestration
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_main_serves_on_the_configured_host_and_port(
    monkeypatch, _stub_mcp_sdk_boundary
):
    monkeypatch.setenv("CANVAS_MCP_HOST", "127.0.0.1")
    monkeypatch.setenv("CANVAS_MCP_PORT", "9100")

    with patch("excalidraw_mcp_server.server.uvicorn.run") as run:
        main()

    assert run.call_args[1]["host"] == "127.0.0.1"
    assert run.call_args[1]["port"] == 9100
    assert run.call_args[0][0] is _stub_mcp_sdk_boundary.sse_app.return_value


@pytest.mark.unit
def test_main_defaults_to_8766():
    """8766 is what run.sh, the Dockerfile and compose all use."""
    with patch("excalidraw_mcp_server.server.uvicorn.run") as run:
        main()

    assert run.call_args[1]["port"] == 8766
    assert "excalidraw-mcp-server:8766" in _allowed_hosts_from_last_call()


@pytest.mark.unit
def test_main_passes_transport_security(_stub_mcp_sdk_boundary):
    with patch("excalidraw_mcp_server.server.uvicorn.run"):
        main()

    assert "transport_security" in _stub_mcp_sdk_boundary.sse_app.call_args[1]


# --------------------------------------------------------------------------
# registration
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_the_registered_tool_names_are_the_documented_ones(_stub_mcp_sdk_boundary):
    """Tool names are the API the model is prompted against, so pin them."""
    from excalidraw_mcp_server.server import build_server

    build_server()

    assert set(_stub_mcp_sdk_boundary.registered) == {
        "read_me",
        "draw_elements",
        "get_canvas",
        "delete_elements",
        "clear_canvas",
    }


@pytest.mark.unit
def test_tools_share_the_store_passed_to_build_server(_stub_mcp_sdk_boundary):
    """Every tool must read and write the same scenes.

    build_server closes over the store; a per-tool store would mean draws
    landing somewhere get_canvas never looks.
    """
    import asyncio
    import json

    from excalidraw_mcp_server.server import build_server

    captured = {}

    def fake_tool(*_args, **_kwargs):
        def decorate(fn):
            captured[fn.__name__] = fn
            return fn

        return decorate

    _stub_mcp_sdk_boundary.tool = fake_tool
    build_server(store=SceneStore())

    asyncio.run(
        captured["draw_elements"](
            elements='[{"type":"rectangle","x":0,"y":0,"width":10,"height":10}]',
            canvas_id="shared",
        )
    )
    out = json.loads(asyncio.run(captured["get_canvas"](canvas_id="shared")))
    assert out["count"] == 1
