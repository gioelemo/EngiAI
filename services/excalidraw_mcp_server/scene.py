"""In-memory scene store for the canvas MCP server.

Deliberately free of any ``mcp`` import so the interesting logic -- validation,
id assignment, eviction, the caps -- is testable without the SDK, and so the
same code can be exercised from a plain REPL. ``server.py`` is the only module
that touches the SDK, and it holds nothing but registration and transport.

A scene is a flat list of Excalidraw element dicts keyed by ``canvas_id``. The
store does not know what a conversation is; the agent passes the thread id.
"""

import contextlib
import json
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Element types the frontend can render. `convertToExcalidrawElements` accepts a
# few more (image, frame, embeddable), but they need bound files or children
# that this tool surface has no way to supply, so accepting them would produce
# elements that silently render as nothing.
SUPPORTED_TYPES = frozenset(
    {"rectangle", "ellipse", "diamond", "arrow", "line", "text"}
)

# Numeric geometry keys coerced to float, so an LLM writing "100" instead of 100
# does not produce an element the frontend quietly drops.
_NUMERIC_KEYS = ("x", "y", "width", "height", "angle")

# Caps. An LLM can emit an arbitrarily large payload, and this process holds
# every canvas in memory for the lifetime of the container.
MAX_SCENES = int(os.getenv("CANVAS_MAX_SCENES", "64"))
MAX_ELEMENTS = int(os.getenv("CANVAS_MAX_ELEMENTS", "2000"))
MAX_BYTES = int(os.getenv("CANVAS_MAX_BYTES", "2000000"))


class SceneError(ValueError):
    """Rejected input.

    The message is written for the model, not for a log file: it is returned as
    the tool result, and a specific one is the difference between the agent
    fixing its payload and retrying the same broken call.
    """


@dataclass
class Scene:
    """One canvas."""

    elements: list[dict[str, Any]] = field(default_factory=list)
    version: int = 0
    updated_at: str = ""
    source: str = "agent"
    synced_from_ui_at: str | None = None

    def bounds(self) -> dict[str, float] | None:
        """Bounding box of the scene, or None when empty."""
        if not self.elements:
            return None
        xs = [float(el.get("x", 0)) for el in self.elements]
        ys = [float(el.get("y", 0)) for el in self.elements]
        x2 = [
            x + float(el.get("width", 0))
            for x, el in zip(xs, self.elements, strict=True)
        ]
        y2 = [
            y + float(el.get("height", 0))
            for y, el in zip(ys, self.elements, strict=True)
        ]
        return {
            "min_x": min(xs),
            "min_y": min(ys),
            "max_x": max(x2),
            "max_y": max(y2),
        }

    def summary(self) -> dict[str, Any]:
        """Everything about the scene except the elements themselves."""
        types: dict[str, int] = {}
        for el in self.elements:
            key = str(el.get("type", "unknown"))
            types[key] = types.get(key, 0) + 1
        return {
            "count": len(self.elements),
            "types": types,
            "bounds": self.bounds(),
            "version": self.version,
            "updated_at": self.updated_at,
            "source": self.source,
            "synced_from_ui_at": self.synced_from_ui_at,
        }


def _now() -> str:
    return datetime.now(UTC).isoformat()


def parse_elements(elements_json: str) -> list[dict[str, Any]]:
    """Parse and validate the ``elements`` argument of a tool call.

    Raises:
        SceneError: with a message aimed at the model.
    """
    if not isinstance(elements_json, str):
        raise SceneError(
            f"elements must be a JSON array string, got {type(elements_json).__name__}"
        )

    encoded = len(elements_json.encode("utf-8"))
    if encoded > MAX_BYTES:
        raise SceneError(
            f"elements payload is {encoded} bytes, over the {MAX_BYTES} limit. "
            "Draw fewer elements per call -- append mode lets you build the "
            "scene up over several calls."
        )

    try:
        parsed = json.loads(elements_json)
    except json.JSONDecodeError as exc:
        raise SceneError(
            f"elements is not valid JSON: {exc}. It must be a JSON array with "
            'no trailing commas and no comments, e.g. [{"type":"rectangle",'
            '"x":0,"y":0,"width":100,"height":50}]'
        ) from exc

    if not isinstance(parsed, list):
        raise SceneError(
            f"elements must be a JSON ARRAY, got a {type(parsed).__name__}. "
            "Wrap a single element in [ ]."
        )

    out: list[dict[str, Any]] = []
    for index, raw in enumerate(parsed):
        if not isinstance(raw, dict):
            raise SceneError(
                f"element {index} is a {type(raw).__name__}, expected an object"
            )

        el = dict(raw)
        el_type = el.get("type")
        if el_type not in SUPPORTED_TYPES:
            raise SceneError(
                f"element {index} has type {el_type!r}; supported types are "
                f"{', '.join(sorted(SUPPORTED_TYPES))}"
            )

        if el_type == "text" and not str(el.get("text", "")).strip():
            raise SceneError(f"element {index} is a text element with no 'text'")

        for key in _NUMERIC_KEYS:
            if key in el:
                try:
                    el[key] = float(el[key])
                except (TypeError, ValueError) as exc:
                    raise SceneError(
                        f"element {index} has non-numeric {key}={el[key]!r}"
                    ) from exc

        out.append(el)

    return out


class SceneStore:
    """Canvases keyed by id, with LRU eviction and optional disk persistence.

    Access is guarded by a lock: uvicorn serves the SSE app on a threadpool, so
    two tool calls for different conversations can land concurrently.
    """

    def __init__(self, max_scenes: int = MAX_SCENES, state_dir: str | None = None):
        self._scenes: OrderedDict[str, Scene] = OrderedDict()
        self._max_scenes = max_scenes
        self._lock = threading.RLock()
        self._state_dir: Path | None = None
        if state_dir:
            self._state_dir = Path(state_dir)
            self._load_from_disk()

    # -- internals ---------------------------------------------------------

    def _touch(self, canvas_id: str) -> Scene:
        """Fetch (creating if needed) and mark as most-recently-used."""
        scene = self._scenes.get(canvas_id)
        if scene is None:
            scene = Scene()
            self._scenes[canvas_id] = scene
            while len(self._scenes) > self._max_scenes:
                evicted, _ = self._scenes.popitem(last=False)
                logger.info(
                    "Evicted canvas %s (max_scenes=%s)", evicted, self._max_scenes
                )
                self._delete_from_disk(evicted)
        else:
            self._scenes.move_to_end(canvas_id)
        return scene

    def _commit(self, scene: Scene, canvas_id: str, source: str) -> None:
        scene.version += 1
        scene.updated_at = _now()
        scene.source = source
        if source == "user":
            scene.synced_from_ui_at = scene.updated_at
        self._persist(canvas_id, scene)

    def _path_for(self, canvas_id: str) -> Path | None:
        if self._state_dir is None:
            return None
        # canvas_id is a thread id from the app, but it arrives over the wire:
        # keep it to one path segment so it cannot escape the state dir.
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in canvas_id)
        return self._state_dir / f"{safe or 'default'}.json"

    def _persist(self, canvas_id: str, scene: Scene) -> None:
        path = self._path_for(canvas_id)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "elements": scene.elements,
                "version": scene.version,
                "updated_at": scene.updated_at,
                "source": scene.source,
                "synced_from_ui_at": scene.synced_from_ui_at,
            }
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload))
            tmp.replace(path)
        except OSError:
            # Persistence is a convenience -- a container restart losing a
            # drawing is survivable, a tool call failing because the disk is
            # read-only is not.
            logger.warning("Could not persist canvas %s", canvas_id, exc_info=True)

    def _delete_from_disk(self, canvas_id: str) -> None:
        path = self._path_for(canvas_id)
        if path is None:
            return
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)

    def _load_from_disk(self) -> None:
        if self._state_dir is None or not self._state_dir.is_dir():
            return
        for path in sorted(self._state_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text())
                self._scenes[path.stem] = Scene(
                    elements=payload.get("elements", []),
                    version=payload.get("version", 0),
                    updated_at=payload.get("updated_at", ""),
                    source=payload.get("source", "agent"),
                    synced_from_ui_at=payload.get("synced_from_ui_at"),
                )
            except (OSError, json.JSONDecodeError, AttributeError):
                logger.warning(
                    "Ignoring unreadable canvas file %s", path, exc_info=True
                )
        if self._scenes:
            logger.info(
                "Restored %d canvas(es) from %s", len(self._scenes), self._state_dir
            )

    # -- public API --------------------------------------------------------

    def get(self, canvas_id: str) -> Scene:
        """Read a canvas. Reading an unknown one does not create it.

        Returning a transient empty Scene rather than storing one keeps reads
        non-destructive: an entry created here would count towards max_scenes
        and could evict a real canvas, so a get_canvas for a chat that has not
        drawn anything -- or for a mistyped id -- would silently throw away
        somebody's drawing.
        """
        with self._lock:
            scene = self._scenes.get(canvas_id)
            if scene is None:
                return Scene()
            self._scenes.move_to_end(canvas_id)
            return scene

    def draw(
        self,
        canvas_id: str,
        elements: list[dict[str, Any]],
        mode: str = "append",
        source: str = "agent",
    ) -> dict[str, Any]:
        """Add or replace elements. Returns the ids assigned, for later edits."""
        if mode not in ("append", "replace"):
            raise SceneError(f"mode must be 'append' or 'replace', got {mode!r}")

        with self._lock:
            scene = self._touch(canvas_id)
            existing = [] if mode == "replace" else list(scene.elements)
            taken = {str(el.get("id")) for el in existing if el.get("id")}

            total = len(existing) + len(elements)
            if total > MAX_ELEMENTS:
                raise SceneError(
                    f"that would put {total} elements on the canvas, over the "
                    f"{MAX_ELEMENTS} limit. Use clear_canvas or "
                    "delete_elements first, or draw a simpler diagram."
                )

            assigned: list[str] = []
            counter = len(existing)
            for el in elements:
                el_id = str(el.get("id") or "")
                if not el_id or el_id in taken:
                    while f"el-{counter}" in taken:
                        counter += 1
                    el_id = f"el-{counter}"
                el["id"] = el_id
                taken.add(el_id)
                assigned.append(el_id)

            scene.elements = existing + elements
            self._commit(scene, canvas_id, source)

            return {
                "ok": True,
                "mode": mode,
                "added": len(elements),
                "total": len(scene.elements),
                "ids": assigned,
                "bounds": scene.bounds(),
            }

    def delete(self, canvas_id: str, ids: list[str]) -> dict[str, Any]:
        with self._lock:
            scene = self._touch(canvas_id)
            wanted = {i.strip() for i in ids if i.strip()}
            if not wanted:
                raise SceneError(
                    "no ids given; pass a comma-separated list, e.g. 'el-1,el-2'"
                )

            kept = [el for el in scene.elements if str(el.get("id")) not in wanted]
            deleted = len(scene.elements) - len(kept)
            present = {str(el.get("id")) for el in scene.elements}

            scene.elements = kept
            self._commit(scene, canvas_id, "agent")

            return {
                "ok": True,
                "deleted": deleted,
                "missing": sorted(wanted - present),
                "total": len(kept),
            }

    def clear(self, canvas_id: str) -> dict[str, Any]:
        with self._lock:
            scene = self._touch(canvas_id)
            cleared = len(scene.elements)
            scene.elements = []
            self._commit(scene, canvas_id, "agent")
            return {"ok": True, "cleared": cleared, "total": 0}
