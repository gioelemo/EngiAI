"""Backwards-compatible re-export of the MCP client.

The implementation moved to :mod:`src.tools.mcp_client`: it is agent-side code
-- imported by ``src/agents/`` and never by anything running inside this
server's image -- and a second MCP-backed agent would otherwise have had to
import its client from the printer server's package.

Kept for anything importing from the old path -- deployments, notebooks, or a
checkout that predates the move. Its behaviour is pinned by the identity
tests in ``tests/test_tools/test_mcp_client.py``, which assert both names
here resolve to the same class as the real module's.

Note this module is NOT importable inside the Prusa server container: its
Dockerfile copies only ``services/prusa_mcp_server``, so ``src`` is absent.
Nothing in the image imports it, which is the point of the move.
"""

from src.tools.mcp_client import (
    NEST_ASYNCIO_AVAILABLE,
    MCPSSEClient,
    PrusaMCPClient,
)

__all__ = ["NEST_ASYNCIO_AVAILABLE", "MCPSSEClient", "PrusaMCPClient"]
