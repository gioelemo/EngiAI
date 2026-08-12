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

Known limitation -- an UNEXPORTED drawing is not protected from an agent turn.
The UI only learns what is on the canvas when the user presses "Send to Chat";
the component pushes its scene out at no other time. So a user who draws
something, does not send it, and then asks the agent to draw will have their
strokes replaced by what the pull returns. ``scene_version`` protects work in
progress from ordinary reruns, which is a different thing.

Closing it needs the canvas exported before every message -- an extra rerun per
turn for a case that only arises when the user draws and then declines to
share it. Deliberately not done here; press "Send to Chat" first and the
drawing is both visible to the agent and safe.
"""

import hashlib
import json
import logging
from typing import Any

import streamlit as st

from config import config
from src.tools.mcp_client import MCPSSEClient

logger = logging.getLogger(__name__)

# Tool names that mean "the whiteboard may have changed". Used to decide
# whether a turn is worth a round trip to the server at all -- most turns never
# touch the canvas, and a pull costs an SSE connect.
CANVAS_TOOL_NAMES = frozenset({"draw_elements", "delete_elements", "clear_canvas"})

# Consecutive push failures after which the UI stops trying for this session.
# The push is on the critical path before agent.invoke, so an unreachable-but-
# not-refused host would otherwise stall every turn for the connect timeout.
_MAX_PUSH_FAILURES = 3


def _client() -> MCPSSEClient | None:
    if not config.canvas_enabled:
        return None
    return MCPSSEClient(server_url=config.canvas_mcp_url)


def turn_touched_canvas(messages: list[Any]) -> bool:
    """Did this turn call a tool that can change the whiteboard?

    ``get_canvas`` is deliberately absent: reading the scene does not change
    it, so a turn that only read needs no pull.
    """
    return any(
        getattr(message, "name", None) in CANVAS_TOOL_NAMES for message in messages
    )


def scene_has_user_sync(canvas_id: str) -> bool:
    """Does the server still believe the user's drawing was pushed to it?

    ``synced_from_ui_at`` is stamped when the UI pushes with ``source="user"``
    and lives with the scene, so it goes away if the scene does -- eviction past
    CANVAS_MAX_SCENES, or a restart. That is the signal that a fingerprint the
    UI is holding has gone stale.
    """
    client = _client()
    if client is None:
        return False
    try:
        raw = client.call_tool_sync(
            "get_canvas", canvas_id=canvas_id, include_elements=False
        )
        return json.loads(raw).get("synced_from_ui_at") is not None
    except (AttributeError, OSError, RuntimeError, ValueError):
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
    except (AttributeError, OSError, RuntimeError, ValueError):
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
    except (AttributeError, OSError, RuntimeError, ValueError):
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
    # sha256 rather than hash(): PYTHONHASHSEED randomises the builtin per
    # process, so a fingerprint stored anywhere durable -- which is exactly what
    # the persistence work adds next -- would compare unequal forever after a
    # restart, and silently re-push on every turn.
    payload = json.dumps(elements, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def active_canvas_id() -> str:
    """The canvas key for the current conversation.

    Same value as the LangGraph thread_id, which is what the supervisor injects
    into the agent -- so the UI and the agent address the same scene.
    """
    return st.session_state.get("active_chat_id") or "default"


def push_canvas_before_turn() -> None:
    """Send the user's drawing to the canvas server, if it changed.

    Gated on a fingerprint so an unchanged scene is not re-sent every turn. In
    practice this fires after "Send to Chat" or a canvas-server restart.
    """
    canvas_id = active_canvas_id()
    scene = st.session_state.get("canvas_scenes", {}).get(canvas_id)
    if scene is None:
        return

    # Stop trying after repeated failures. The push sits on the critical path
    # before agent.invoke and inherits the SSE client's connect timeout, so a
    # host that accepts connections but never answers would cost every turn a
    # stall -- and because the fingerprint is only recorded on success, it would
    # do so forever. A refused port is instant, so this only bites the hung case.
    if st.session_state.get("canvas_push_failures", 0) >= _MAX_PUSH_FAILURES:
        return

    fingerprint = scene_fingerprint(scene)
    pushed = st.session_state.setdefault("canvas_pushed_fingerprint", {})

    # A matching fingerprint only means "we already sent this" if the server
    # still has it. The scene goes away on eviction past CANVAS_MAX_SCENES or a
    # restart, taking synced_from_ui_at with it -- and without this check the UI
    # would never re-push, leaving the agent permanently blind to the user's
    # work with nothing to indicate why.
    if pushed.get(canvas_id) == fingerprint:
        if scene_has_user_sync(canvas_id):
            return
        logger.info("Canvas server lost the scene for %s; re-pushing", canvas_id)
        pushed.pop(canvas_id, None)

    if push_scene(canvas_id, scene):
        pushed[canvas_id] = fingerprint
        st.session_state.canvas_push_failures = 0
    else:
        st.session_state.canvas_push_failures = (
            st.session_state.get("canvas_push_failures", 0) + 1
        )


def pull_canvas_after_turn(result: Any, messages_before: int) -> None:
    """Read back anything the agent drew, so the next render shows it.

    Only when the turn actually called a drawing tool -- most turns never touch
    the whiteboard and a pull costs an SSE round trip.

    Bumping ``canvas_apply_seq`` is what makes the component write the scene:
    it only applies ``elements`` when ``scene_version`` changes, which is what
    stops ordinary reruns from wiping a drawing in progress.
    """
    try:
        new_messages = (result or {}).get("messages", [])[messages_before:]
    except (AttributeError, TypeError):
        return

    if not turn_touched_canvas(new_messages):
        return

    canvas_id = active_canvas_id()
    scene = pull_scene(canvas_id)
    if scene is None:
        return

    st.session_state.setdefault("canvas_scenes", {})[canvas_id] = scene
    st.session_state.canvas_apply_seq = st.session_state.get("canvas_apply_seq", 0) + 1
    # The server's copy now matches ours, so the next turn need not push it back.
    st.session_state.setdefault("canvas_pushed_fingerprint", {})[canvas_id] = (
        scene_fingerprint(scene)
    )
