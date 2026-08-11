"""Bridge utilities for Excalidraw canvas export processing."""

import base64
import io
from datetime import datetime
from typing import Any

from streamlit_excalidraw import excalidraw_whiteboard


class InvalidCanvasDataError(ValueError):
    """Raised when canvas data is invalid or malformed."""


def get_excalidraw_whiteboard(
    height: int = 650,
    key: str | None = None,
    trigger_export: bool = False,
    elements: str | None = None,
    scene_version: str | None = None,
) -> dict[str, Any] | None:
    """
    Render an Excalidraw whiteboard and get export data.

    Parameters
    ----------
    height : int
        Height of the whiteboard in pixels. Default is 650.
    key : str or None
        An optional key that uniquely identifies this component.
    trigger_export : bool
        If True, triggers the export of the canvas. Default is False.
    elements : str or None
        JSON array string of Excalidraw elements to draw into the canvas.
        ``None`` leaves whatever is there alone.
    scene_version : str or None
        Opaque token controlling *when* ``elements`` is written. The component
        replaces the scene only when this value changes, so the reruns
        Streamlit performs constantly do not wipe what the user is drawing.

    Returns
    -------
    dict or None
        ``None`` until an export is triggered, then a dict with ``png``,
        ``elements`` and ``exported_at`` -- see :func:`normalize_component_value`.

    Raises
    ------
    InvalidCanvasDataError
        If the component returns something that is neither the 0.2.0 dict nor a
        0.1.x string. Deliberately not caught: it means the installed component
        does not match this code, and failing loudly beats rendering a canvas
        that silently cannot export.
    """
    return normalize_component_value(
        excalidraw_whiteboard(
            height=height,
            key=key,
            trigger_export=trigger_export,
            elements=elements,
            scene_version=scene_version,
        )
    )


def normalize_component_value(value: Any) -> dict[str, Any] | None:
    """Coerce whatever the component returned into the 0.2.0 dict shape.

    0.1.x returned a bare base64 PNG string; 0.2.0 returns
    ``{"png", "elements", "exported_at"}``. Both are accepted here because the
    dependency is pinned by git ref, and a developer whose environment still
    holds the old wheel (pip caches by version, and 0.1.0 was published under
    the same unpinned URL) would otherwise get
    ``TypeError: argument of type 'str' is not iterable`` from the middle of
    the chat page rather than anything pointing at the cause.
    """
    if value is None:
        return None

    if isinstance(value, str):
        # Legacy 0.1.x: a bare PNG data URL, or "" for an empty canvas.
        return {"png": value or None, "elements": "[]", "exported_at": None}

    if isinstance(value, dict):
        return {
            "png": value.get("png"),
            "elements": value.get("elements", "[]"),
            "exported_at": value.get("exported_at"),
        }

    raise InvalidCanvasDataError(
        f"unexpected component value of type {type(value).__name__}"
    )


def process_canvas_export(
    export: dict[str, Any] | str, custom_message: str | None = None
) -> dict:
    """Process the exported canvas data and create a mock file for chat.

    Parameters
    ----------
    export : dict or str
        The component's return value: the 0.2.0 dict, or a bare base64 PNG
        data URL from 0.1.x.
    custom_message : str or None
        Optional custom message to include with the canvas

    Returns
    -------
    dict
        Dictionary with 'text' and 'files' keys for chat processing

    Raises
    ------
    InvalidCanvasDataError
        If there is no usable PNG -- which includes an export of an empty
        canvas, where 0.2.0 reports ``png=None``.
    """
    normalized = normalize_component_value(export)
    base64_data = normalized["png"] if normalized else None

    if not base64_data or "," not in base64_data:
        raise InvalidCanvasDataError

    # Decode the image
    base64_content = base64_data.split(",", 1)[1]
    image_bytes = base64.b64decode(base64_content)

    # Create mock uploaded file
    class MockUploadedFile:
        def __init__(self, data: bytes, name: str, type_: str):
            self._data = io.BytesIO(data)
            self.name = name
            self.type = type_
            self.size = len(data)

        def read(self) -> bytes:
            return self._data.read()

        def seek(self, pos: int) -> int:
            return self._data.seek(pos)

        def getvalue(self) -> bytes:
            return self._data.getvalue()

    mock_file = MockUploadedFile(
        image_bytes,
        f"canvas-{datetime.now().strftime('%Y%m%d-%H%M%S')}.png",
        "image/png",
    )

    # Use custom message if provided, otherwise use default
    message_text = custom_message or "Here's my whiteboard drawing:"
    return {"text": message_text, "files": [mock_file]}
