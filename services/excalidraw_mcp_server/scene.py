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

VALID_SOURCES = frozenset({"agent", "user"})

# Numeric geometry keys coerced to float, so an LLM writing "100" instead of 100
# does not produce an element the frontend quietly drops.
_NUMERIC_KEYS = ("x", "y", "width", "height", "angle")

# An arrow or line needs at least a start and an end, each an [x, y] pair.
_MIN_POINTS = 2
_POINT_LEN = 2


def _int_env(name: str, default: int) -> int:
    """Read an int from the environment, warning rather than crashing on junk.

    These are read at import, so a typo like CANVAS_MAX_SCENES=64x would
    otherwise take the container down at start with a bare traceback and leave
    it restart-looping.
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("%s=%r is not an integer; using %d", name, raw, default)
        return default


# Caps. An LLM can emit an arbitrarily large payload, and this process holds
# every canvas in memory for the lifetime of the container.
MAX_SCENES = _int_env("CANVAS_MAX_SCENES", 64)
MAX_ELEMENTS = _int_env("CANVAS_MAX_ELEMENTS", 2000)
MAX_BYTES = _int_env("CANVAS_MAX_BYTES", 2_000_000)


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

        if "points" in el:
            el["points"] = _clean_points(index, el["points"])

        out.append(el)

    return out


def _clean_points(index: int, points: Any) -> list[list[float]]:
    """Validate an arrow/line's points, which escape the x/y/width coercion."""
    if not isinstance(points, list) or len(points) < _MIN_POINTS:
        raise SceneError(
            f"element {index} has points={points!r}; expected at least two "
            "[x, y] pairs, e.g. [[0,0],[100,0]]"
        )
    cleaned: list[list[float]] = []
    for pair in points:
        if not isinstance(pair, list | tuple) or len(pair) != _POINT_LEN:
            raise SceneError(
                f"element {index} has a malformed point {pair!r}; each point is "
                "an [x, y] pair"
            )
        try:
            cleaned.append([float(pair[0]), float(pair[1])])
        except (TypeError, ValueError) as exc:
            raise SceneError(
                f"element {index} has a non-numeric point {pair!r}"
            ) from exc
    return cleaned


def check_bindings(elements: list[dict[str, Any]]) -> None:
    """Reject arrows bound to ids that are not on the canvas.

    The cheatsheet pushes startBinding/endBinding hard, so a hallucinated
    elementId is among the likeliest things to go wrong -- and without this it
    is the one failure that returns success, drawing an arrow bound to nothing
    while reporting ok. Checked against the assembled scene, so an arrow may
    legitimately reference a shape that appears later in the same payload.
    """
    known = {str(el.get("id")) for el in elements if el.get("id") is not None}
    for el in elements:
        for side in ("startBinding", "endBinding"):
            binding = el.get(side)
            if not isinstance(binding, dict):
                continue
            target = binding.get("elementId")
            if target is not None and str(target) not in known:
                raise SceneError(
                    f"element {el.get('id')!r} has {side} pointing at "
                    f"{target!r}, which is not on the canvas. Bind only to ids "
                    "you supplied in this call or got back from a previous "
                    "draw_elements/get_canvas."
                )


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
        restored: dict[str, Scene] = {}
        for path in sorted(self._state_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text())
                # Re-validated rather than trusted. A truncated or hand-edited
                # scene carrying a non-numeric x would otherwise turn every
                # later get_canvas into an uncaught ValueError out of
                # Scene.bounds() -- a bare transport error, which is the thing
                # the rest of this surface works to avoid.
                elements = parse_elements(json.dumps(payload.get("elements", [])))
                restored[path.stem] = Scene(
                    elements=elements,
                    version=payload.get("version", 0),
                    updated_at=payload.get("updated_at", ""),
                    source=payload.get("source", "agent"),
                    synced_from_ui_at=payload.get("synced_from_ui_at"),
                )
            except (OSError, json.JSONDecodeError, AttributeError, SceneError):
                logger.warning(
                    "Ignoring unreadable canvas file %s", path, exc_info=True
                )

        # Newest last, and no more than the cap: restoring every file would
        # leave a process holding more canvases than max_scenes, which _touch
        # only trims when a *new* canvas is created. Sorting by updated_at also
        # means the reconstructed LRU order matches real use rather than
        # filename order, so the first eviction after a restart does not drop
        # the most recently used drawing.
        keep = sorted(restored.items(), key=lambda kv: kv[1].updated_at)
        for canvas_id, restored_scene in keep[-self._max_scenes :]:
            self._scenes[canvas_id] = restored_scene

        if self._scenes:
            dropped = len(restored) - len(self._scenes)
            logger.info(
                "Restored %d canvas(es) from %s%s",
                len(self._scenes),
                self._state_dir,
                f" ({dropped} older left on disk)" if dropped else "",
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
        if source not in VALID_SOURCES:
            # Validated for the same reason as mode, and it matters more:
            # _commit treats source="user" as "the UI pushed the user's drawing
            # across" and stamps synced_from_ui_at. A model that sets it would
            # make get_canvas report a sync that never happened, and the agent
            # would then believe it had seen hand-drawn content it never saw.
            # The agent injects this via hidden_args; nothing should be able to
            # set it from the model side even so.
            raise SceneError(
                f"source must be one of {', '.join(sorted(VALID_SOURCES))}, "
                f"got {source!r}"
            )

        with self._lock:
            # Counted BEFORE _touch: _touch creates on miss and evicts to stay
            # under max_scenes, so rejecting here afterwards would mean an
            # over-size payload could still have destroyed somebody's canvas on
            # its way to being refused.
            existing_scene = self._scenes.get(canvas_id)
            existing_count = (
                0
                if existing_scene is None or mode == "replace"
                else len(existing_scene.elements)
            )
            total = existing_count + len(elements)
            if total > MAX_ELEMENTS:
                raise SceneError(
                    f"that would put {total} elements on the canvas, over the "
                    f"{MAX_ELEMENTS} limit. Use clear_canvas or "
                    "delete_elements first, or draw a simpler diagram."
                )

            scene = self._touch(canvas_id)
            existing = [] if mode == "replace" else list(scene.elements)
            taken = {str(el.get("id")) for el in existing if el.get("id")}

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

            # Against the assembled scene, so an arrow may reference a shape
            # that appears later in the same payload, or one already drawn.
            check_bindings(existing + elements)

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
        wanted = {i.strip() for i in ids if i.strip()}
        if not wanted:
            raise SceneError(
                "no ids given; pass a comma-separated list, e.g. 'el-1,el-2'"
            )

        with self._lock:
            # Removing from a canvas that does not exist is a no-op, not a
            # reason to create one. _touch would insert an entry, count it
            # towards max_scenes and potentially evict a real drawing -- the
            # same hazard get() was changed to avoid.
            if canvas_id not in self._scenes:
                return {
                    "ok": True,
                    "deleted": 0,
                    "missing": sorted(wanted),
                    "total": 0,
                }

            scene = self._touch(canvas_id)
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
            # As in delete(): clearing a canvas that was never drawn on is
            # already true. Creating one here would also persist an empty file
            # for it, on top of the eviction hazard.
            if canvas_id not in self._scenes:
                return {"ok": True, "cleared": 0, "total": 0}

            scene = self._touch(canvas_id)
            cleared = len(scene.elements)
            scene.elements = []
            self._commit(scene, canvas_id, "agent")
            return {"ok": True, "cleared": cleared, "total": 0}
