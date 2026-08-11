"""Excalidraw canvas MCP server with SSE transport.

Holds a scene per ``canvas_id`` and exposes five tools for drawing on it. All
the logic lives in ``scene.py`` and ``tools.py``, which import nothing from the
MCP SDK; this module is registration plus transport, mirroring
``services/prusa_mcp_server/server.py``.

Why this exists rather than the upstream ``excalidraw/excalidraw-mcp``: that
one is an MCP *App*, whose ``create_view`` returns only a checkpoint id and
whose rendering requires an MCP-Apps-capable host to fetch a ``ui://`` resource
and mount Excalidraw in a sandboxed iframe. Streamlit is not such a host, and
EngiAI already has its own Excalidraw component to drive.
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
# http://localhost:8766/sse sends "Host: localhost:8766" and is rejected with
# 421 if only "localhost" is listed. Both forms are therefore generated for
# every default host.
DEFAULT_ALLOWED_HOST_NAMES = ("localhost", "127.0.0.1", "excalidraw-mcp-server")

DEFAULT_PORT = 8766


def _default_allowed_hosts(port: int) -> list[str]:
    """Bare and port-qualified forms of each default host."""
    return [
        entry
        for name in DEFAULT_ALLOWED_HOST_NAMES
        for entry in (name, f"{name}:{port}")
    ]


def _allowed_hosts(port: int) -> list[str]:
    """The Host allowlist, from CANVAS_MCP_ALLOWED_HOSTS or the defaults.

    Only the namespaced name is read. The un-namespaced MCP_ALLOWED_HOSTS is
    deliberately ignored here: compose loads the whole .env into every service,
    so honouring it would mean one value applied to this server and the Prusa
    one, each rejecting the other's hostname with 421 -- the collision this
    server's arrival is what forced a fix for.

    Falls back on the PARSED entries rather than the raw string: "," and "   "
    are truthy but parse to nothing, and an empty allowlist is not "allow
    everything" -- the SDK's validator rejects every host, so the server would
    answer 421 to all traffic including its own healthcheck.
    """
    override = os.getenv("CANVAS_MCP_ALLOWED_HOSTS")
    entries = [h.strip() for h in (override or "").split(",") if h.strip()]
    return entries or _default_allowed_hosts(port)


def build_server(store=None):
    """Create the MCPServer with the five canvas tools registered.

    Imports the SDK lazily so this module can be imported (and its env handling
    unit-tested) in an environment where the SDK is stubbed or absent.
    """
    from mcp.server.mcpserver import MCPServer  # noqa: PLC0415

    from excalidraw_mcp_server import tools  # noqa: PLC0415
    from excalidraw_mcp_server.scene import SceneStore  # noqa: PLC0415

    if store is None:
        store = SceneStore(state_dir=os.getenv("CANVAS_STATE_DIR") or None)

    mcp = MCPServer("excalidraw-canvas", version="0.1.0")

    # Docstrings below are the tool descriptions the model sees, so they carry
    # the argument documentation rather than implementation notes.

    @mcp.tool()
    async def read_me() -> str:
        """Read this BEFORE drawing for the first time in a conversation.

        Returns the Excalidraw element format: the supported element types and
        their fields, the coordinate system, how to label and connect shapes,
        the colour palette, and sizing rules that keep a diagram readable.
        """
        return tools.read_me()

    @mcp.tool()
    async def draw_elements(
        elements: str,
        mode: str = "append",
        canvas_id: str = "default",
        source: str = "agent",
    ) -> str:
        """Draw on the user's whiteboard.

        elements: a JSON ARRAY, as a string, of Excalidraw elements. For
          example: '[{"type":"rectangle","x":100,"y":100,"width":200,
          "height":100,"backgroundColor":"#a5d8ff","fillStyle":"solid",
          "label":{"text":"Beam"}}]'. Call read_me() first if unsure.
        mode: "append" (default) adds to what is already there; "replace"
          swaps the whole canvas.
        Returns JSON with the ids assigned to the new elements -- use those to
        bind arrows or delete them later -- plus the new total and bounds.
        """
        return tools.draw_elements(
            store, elements, mode=mode, canvas_id=canvas_id, source=source
        )

    @mcp.tool()
    async def get_canvas(
        include_elements: bool = True, canvas_id: str = "default"
    ) -> str:
        """Read what is currently on the user's whiteboard.

        Includes anything the user drew by hand, as of the last time they sent
        it across -- see synced_from_ui_at in the reply; if it is null you are
        seeing only your own elements.

        include_elements: false returns just the summary (count, types,
          bounds), which is enough to tell whether the canvas is empty.
        """
        return tools.get_canvas(
            store, include_elements=include_elements, canvas_id=canvas_id
        )

    @mcp.tool()
    async def delete_elements(ids: str, canvas_id: str = "default") -> str:
        """Delete specific elements from the whiteboard.

        ids: comma-separated element ids, e.g. "el-3,el-4". These come back
          from draw_elements or get_canvas.
        Returns JSON with how many were deleted and any ids that were not
        found.
        """
        return tools.delete_elements(store, ids, canvas_id=canvas_id)

    @mcp.tool()
    async def clear_canvas(canvas_id: str = "default") -> str:
        """Erase the whole whiteboard. Returns how many elements were removed."""
        return tools.clear_canvas(store, canvas_id=canvas_id)

    return mcp


def main():
    """Run the canvas MCP server with SSE transport."""
    from mcp.server.transport_security import (  # noqa: PLC0415
        TransportSecuritySettings,
    )

    host = os.getenv("CANVAS_MCP_HOST", "0.0.0.0")
    port = int(os.getenv("CANVAS_MCP_PORT", str(DEFAULT_PORT)))
    allowed_hosts = _allowed_hosts(port)

    mcp_server = build_server()

    logger.info(f"Serving canvas MCP server over SSE on {host}:{port}")
    logger.info(f"Transport security allowed hosts: {allowed_hosts}")

    # `host` is what the SDK compares incoming Host headers against; the bind
    # address is uvicorn's concern and is passed separately below.
    app = mcp_server.sse_app(
        transport_security=TransportSecuritySettings(allowed_hosts=allowed_hosts),
        host=host,
    )

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
