"""
External Prusa MCP Server with SSE transport.

This server runs the Prusa MCP server with SSE transport, allowing it to run
as a separate service that can be deployed independently.

Targets MCP Python SDK v2. prusa-mcp builds its server on
``mcp.server.mcpserver.MCPServer``, which replaced v1's ``FastMCP``. v2 also
takes transport security as a keyword on ``sse_app()``, so the previous
version of this file -- which monkey-patched ``FastMCP.__init__`` to inject
those settings before importing prusa_mcp -- is no longer needed.
"""

import logging
import os

import uvicorn

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Hosts allowed by the SDK's DNS-rebinding protection. The Docker service name
# must be here or the chatbot container cannot reach the server.
#
# Matching is exact on the Host header, so the port-qualified form is a
# *different* entry from the bare hostname: a request to
# http://localhost:8765/sse sends "Host: localhost:8765" and is rejected with
# 421 if only "localhost" is listed. Both forms are therefore generated for
# every default host.
DEFAULT_ALLOWED_HOST_NAMES = ("localhost", "127.0.0.1", "prusa-mcp-server")


def _default_allowed_hosts(port: int) -> list[str]:
    """Bare and port-qualified forms of each default host."""
    return [
        entry
        for name in DEFAULT_ALLOWED_HOST_NAMES
        for entry in (name, f"{name}:{port}")
    ]


def _allowed_hosts_override() -> str | None:
    """Read the allowlist override, preferring the server-specific variable.

    ``MCP_ALLOWED_HOSTS`` is un-namespaced, so once a second MCP server shares
    the stack (the canvas server) a single value would be applied to both and
    each would reject the other's hostname with HTTP 421. The Prusa-specific
    name wins; the old one still works and warns.

    Empty counts as unset, not as "override with nothing". Otherwise a half-done
    migration -- new name added blank while the old one is still populated --
    would silently discard the configured allowlist, fall back to the defaults,
    and log nothing pointing at the cause.
    """
    override = os.getenv("PRUSA_MCP_ALLOWED_HOSTS")
    if override:
        return override

    override = os.getenv("MCP_ALLOWED_HOSTS")
    if override:
        logger.warning(
            "MCP_ALLOWED_HOSTS is deprecated: it is shared by every MCP server "
            "in the stack. Use PRUSA_MCP_ALLOWED_HOSTS instead."
        )
    return override


def main():
    """Run the Prusa MCP server with SSE transport."""
    from mcp.server.transport_security import (  # noqa: PLC0415
        TransportSecuritySettings,
    )

    # Import the prusa_mcp package (installed via pip). `mcp` here is an
    # MCPServer instance; prusa_mcp's own entry point serves it over stdio,
    # while we re-serve the same instance over SSE.
    from prusa_mcp.server import mcp as mcp_server  # noqa: PLC0415

    host = os.getenv("PRUSA_MCP_HOST", "0.0.0.0")
    port = int(os.getenv("PRUSA_MCP_PORT", "8000"))

    # Fall back on the PARSED result, not the raw string: a value of "," or
    # "   " is truthy but parses to [], and an empty allowlist is not "allow
    # anything" -- the SDK's _validate_host returns False for every host, so the
    # server would answer 421 to everything including its own healthcheck. A
    # trailing comma left behind while editing a list down to one entry is an
    # ordinary way to land there.
    override = _allowed_hosts_override()
    entries = [h.strip() for h in (override or "").split(",") if h.strip()]
    allowed_hosts = entries or _default_allowed_hosts(port)

    logger.info(f"Serving {mcp_server} over SSE on {host}:{port}")
    logger.info(f"Transport security allowed hosts: {allowed_hosts}")

    # v2 accepts transport security directly, so there is nothing to patch.
    # `host` is what the SDK compares incoming Host headers against; the bind
    # address is uvicorn's concern and is passed separately below.
    app = mcp_server.sse_app(
        transport_security=TransportSecuritySettings(allowed_hosts=allowed_hosts),
        host=host,
    )

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
