"""Tool bodies for the canvas MCP server.

Each function takes a :class:`~excalidraw_mcp_server.scene.SceneStore` and the
tool arguments, and returns a JSON string -- which is what an MCP tool result
is. No ``mcp`` import here either, so every branch is testable without the SDK
and ``server.py`` stays a registration shim.

Every argument is ``str``/``int``/``bool`` on purpose. The loader that turns
these into LangChain tools (``src/tools/mcp_tools.py``) maps only scalar JSON
types and collapses everything else to ``str``, so an array-typed argument
would reach the model as a string anyway -- with a schema that lies about it.
Taking ``elements`` as a JSON string is the honest version of that, and it is
also what upstream's own ``create_view(elements: string)`` does.
"""

import json
from pathlib import Path
from typing import Any

from excalidraw_mcp_server.scene import SceneError, SceneStore, parse_elements

_CHEATSHEET = Path(__file__).parent / "CHEATSHEET.md"


def _err(message: str) -> str:
    return json.dumps({"ok": False, "error": message})


def read_me() -> str:
    """Return the element-format reference."""
    try:
        return _CHEATSHEET.read_text()
    except OSError:  # pragma: no cover - only if the image is built wrong
        return (
            "Reference unavailable. Elements are Excalidraw objects: "
            '{"type":"rectangle","x":0,"y":0,"width":200,"height":100}. '
            "Supported types: rectangle, ellipse, diamond, arrow, line, text."
        )


def draw_elements(
    store: SceneStore,
    elements: str,
    mode: str = "append",
    canvas_id: str = "default",
    source: str = "agent",
) -> str:
    """Add elements to a canvas, or replace what is on it."""
    try:
        parsed = parse_elements(elements)
        result = store.draw(canvas_id, parsed, mode=mode, source=source)
    except SceneError as exc:
        return _err(str(exc))
    return json.dumps(result)


def get_canvas(
    store: SceneStore,
    include_elements: bool = True,
    canvas_id: str = "default",
) -> str:
    """Read a canvas: a summary always, the elements themselves on request."""
    scene = store.get(canvas_id)
    payload: dict[str, Any] = scene.summary()
    if include_elements:
        payload["elements"] = scene.elements
    return json.dumps(payload)


def delete_elements(store: SceneStore, ids: str, canvas_id: str = "default") -> str:
    """Remove elements by id."""
    try:
        result = store.delete(canvas_id, ids.split(","))
    except SceneError as exc:
        return _err(str(exc))
    return json.dumps(result)


def clear_canvas(store: SceneStore, canvas_id: str = "default") -> str:
    """Remove everything from a canvas."""
    return json.dumps(store.clear(canvas_id))
