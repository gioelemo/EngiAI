"""Move whiteboard scenes between the canvas MCP server and the Streamlit UI.

The agent draws into the server; the component renders what the UI hands it.
This is the hop between them.

Every function here is fail-soft. The whiteboard is a side feature and the
canvas server is optional, so a server that is down, slow or speaking nonsense
must never take a chat turn with it -- the user would lose an answer over a
drawing they may not have asked for.

Calls go through ``call_tool_sync`` rather than the LangChain tool wrappers in
``src.tools.mcp_tools``: those exist to give a model a typed surface, and the
UI is not a model. It knows exactly which tool it wants and with what
arguments.
"""

import json
import logging
from typing import Any

from config import config
from src.tools.mcp_client import MCPSSEClient

logger = logging.getLogger(__name__)

# Tool names that mean "the whiteboard may have changed". Used to decide
# whether a turn is worth a round trip to the server at all -- most turns never
# touch the canvas, and a pull costs an SSE connect.
CANVAS_TOOL_NAMES = frozenset({"draw_elements", "delete_elements", "clear_canvas"})


def _client() -> MCPSSEClient | None:
    if not config.canvas_enabled:
        return None
    return MCPSSEClient(server_url=config.canvas_mcp_url)


def turn_touched_canvas(messages: list[Any]) -> bool:
    """Did this turn call a tool that can change the whiteboard?

    ``get_canvas`` is deliberately absent: reading the scene does not change
    it, so a turn that only read needs no pull.
    """
    for message in messages:
        name = getattr(message, "name", None)
        if name in CANVAS_TOOL_NAMES:
            return True
    return False


def pull_scene(canvas_id: str) -> list[dict[str, Any]] | None:
    """Fetch a conversation's scene from the server.

    Returns:
        The elements, or ``None`` if the canvas is disabled or anything at all
        went wrong. ``None`` means "leave the whiteboard as it is", which is
        always a safe outcome; an empty list means "the scene is genuinely
        empty" and *will* clear the canvas, so the two must not be conflated.
    """
    client = _client()
    if client is None:
        return None

    try:
        raw = client.call_tool_sync(
            "get_canvas", canvas_id=canvas_id, include_elements=True
        )
        payload = json.loads(raw)
        # AttributeError is in the net on purpose: a well-formed JSON body that
        # is not an object (a bare list, say) would otherwise raise out of
        # .get() below and take the whole chat turn with it -- the one thing
        # this module exists to prevent.
        elements = payload.get("elements")
    except (json.JSONDecodeError, AttributeError, OSError, RuntimeError, ValueError):
        logger.warning(
            "Could not read the whiteboard from the canvas server", exc_info=True
        )
        return None
    if not isinstance(elements, list):
        # call_tool_sync turns a failed call into an error *string*, which
        # parses as JSON only by accident. Anything that is not a list of
        # elements is treated as a failed read.
        logger.warning("Canvas server returned no usable elements: %.200s", raw)
        return None
    return elements


def push_scene(canvas_id: str, elements: list[dict[str, Any]]) -> bool:
    """Send the user's drawing to the server so the agent can see it.

    Uses ``mode="replace"`` and ``source="user"``: this is the UI asserting
    what is on the whiteboard, not adding to it, and ``source`` is what makes
    the server stamp ``synced_from_ui_at`` so the agent can tell how stale its
    view of the user's work is.
    """
    client = _client()
    if client is None:
        return False

    try:
        raw = client.call_tool_sync(
            "draw_elements",
            elements=json.dumps(elements),
            mode="replace",
            canvas_id=canvas_id,
            source="user",
        )
        ok = json.loads(raw).get("ok") is True
    except (json.JSONDecodeError, AttributeError, OSError, RuntimeError, ValueError):
        logger.warning(
            "Could not send the whiteboard to the canvas server", exc_info=True
        )
        return False

    if not ok:
        logger.warning("Canvas server rejected the scene: %.200s", raw)
    return ok


def scene_fingerprint(elements: list[dict[str, Any]] | None) -> str:
    """A cheap, stable key for "has this scene changed since we last pushed?".

    Avoids re-sending an unchanged drawing on every turn. Only used for that
    comparison -- never as the component's ``scene_version``, which must change
    when the UI *wants* a write and would otherwise not fire again after a user
    erased back to a previously pushed state.
    """
    if not elements:
        return "empty"
    return str(hash(json.dumps(elements, sort_keys=True, default=str)))
