"""Human-in-the-loop gate for printer actions that move real hardware.

The Prusa tools are not enumerated anywhere in EngiAI: ``PrusaAgent._create_tools``
calls :func:`src.tools.mcp_tools.load_mcp_tools`, which wraps *every* tool the MCP
server advertises. A tool added server-side therefore becomes callable by the LLM
with no change here and no review -- which is how ``slice_and_print`` arrived
already able to start a print from a chat message.

This module refuses those calls by default. A gated call does not reach the MCP
server until a human has approved that exact call; the model is handed a message
saying so. Approval is deliberately *not* something the model can express: it is
granted by :func:`approve`, called from the UI, and the model never sees a token.
A model that keeps retrying keeps getting refused.

Default-deny also means the gate holds where there is no UI at all -- benchmark
runs, headless scripts, tests -- because nothing there ever calls :func:`approve`.

Four properties do the actual work:

*Allowlist, not denylist.* :data:`UNGATED_TOOLS` names the tools reviewed as
read-only or local-only; everything else is gated, including a tool nobody here
has heard of. A denylist would need updating every time prusa-mcp grows a
mutating tool, and forgetting would silently reopen the exact hole this module
exists to close. The failure mode is inverted deliberately: an unreviewed
read-only tool asks for a needless confirmation, which is annoying, rather than
an unreviewed mutating tool running unasked, which is not.

*Session scoping.* Streamlit serves every browser session from one process, so a
module-global store would let one person see -- and approve -- another person's
printer arguments, and would let an identical call in another session spend that
approval. Every entry records the session that created it and is invisible and
unusable outside it. Access is serialised: script runs are threads.

*One request per call.* A refused retry reuses the pending request for the same
fingerprint rather than stacking duplicates, so a model retry loop cannot produce
several cards whose separate approvals would each authorise a print.

*Single-use, fingerprinted, expiring approvals.* Confirming a print of one file
cannot be replayed onto a different one, a repeat asks again, and a confirmation
left open in an abandoned tab stops being a licence after five minutes.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import threading
import time
import uuid
from typing import Any

logger = logging.getLogger(__name__)

# Tools reviewed as read-only or local-only. Everything the server advertises
# that is NOT on this list is gated, so a mutating tool added upstream is refused
# until someone reviews it rather than being callable the moment it ships.
#
# `connect_login` is here because it authenticates and touches no printer. The
# `get_printer_*` family is pure reads -- gating those would put a confirmation
# prompt in front of "is the printer busy?".
#
# `slice_stl` is here only CONDITIONALLY, see _CONDITIONALLY_SAFE. It looked
# read-only and is not: it takes a model-controlled `output_path` and hands it to
# PrusaSlicer verbatim, and this container mounts /app/data read-write with the
# OAuth token file in it. An ungated call could overwrite prusa_tokens.json with
# g-code. Only the form that names no destination is exempt.
UNGATED_TOOLS: frozenset[str] = frozenset(
    {
        "connect_login",
        "get_printers",
        "get_printer_status",
        "get_printer_jobs",
        "get_printer_files",
        "get_printer_storages",
        "get_printer_tools",
        "get_printer_events",
        "slice_stl",
    }
)


def _slice_stl_is_safe(kwargs: dict[str, Any]) -> bool:
    """A slice_stl call is exempt only when it names no output destination.

    With `output_path` empty the server writes beside the input STL, which is a
    directory the caller already had. With it set, PrusaSlicer writes wherever it
    points -- including over the OAuth token file on the read-write /app/data
    mount -- so that form needs a human to see the destination first.
    """
    return not str(kwargs.get("output_path") or "").strip()


# Tools on UNGATED_TOOLS that are exempt only for particular arguments. The
# predicate returns True when THIS call is safe to run without confirmation.
_CONDITIONALLY_SAFE: dict[str, Any] = {"slice_stl": _slice_stl_is_safe}

# Commands to send_printer_command that start a print. The tool takes a free-form
# command string, so the tool name alone cannot say whether a call prints.
_PRINT_COMMANDS: frozenset[str] = frozenset({"START_PRINT", "RESUME_PRINT"})

# Upstream defaults for `start_print`, which are NOT uniform: slice_and_print
# defaults it True, upload_gcode defaults it False. Getting this backwards means
# either crying wolf on an upload or staying quiet on a print, so it is pinned
# here rather than assumed. Keep in step with the pinned prusa-mcp.
_START_PRINT_DEFAULTS: dict[str, bool] = {
    "slice_and_print": True,
    "upload_gcode": False,
}

# How long an unused approval stays valid. Long enough to read the summary and
# walk to the printer; short enough that a stale browser tab is not a licence.
APPROVAL_TTL_SECONDS = 300

# token -> {"tool", "args", "fingerprint", "session", "created_at", "expires_at",
#           "approved"}. Guarded by _lock: Streamlit runs each script run in its
# own thread, so reads and mutations here genuinely race.
_pending: dict[str, dict[str, Any]] = {}
_lock = threading.RLock()

# The conversation an approval belongs to. A ContextVar rather than a plain
# global because it must differ per Streamlit script run; the UI binds it at the
# top of each run and the gate reads it on the same thread.
_session_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "print_confirmation_session", default=None
)


def bind_session(session_id: str | None) -> None:
    """Bind subsequent gate calls to ``session_id``.

    Called by the UI once per script run. Left unbound -- headless scripts,
    tests, benchmarks -- everything shares the "default" session, which is
    harmless there because nothing in those contexts ever approves anything.
    """
    _session_var.set(session_id or None)


def current_session() -> str:
    """The session gate operations apply to."""
    return _session_var.get() or "default"


def _fingerprint(tool_name: str, kwargs: dict[str, Any]) -> str:
    """Stable digest of a specific call, so an approval cannot be replayed.

    ``default=str`` keeps un-JSON-able arguments from raising: the digest only
    has to be stable and collision-resistant for realistic inputs, not to round
    trip. Keys are sorted so argument order never changes the fingerprint.
    """
    blob = json.dumps({"tool": tool_name, "args": kwargs}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _purge_expired() -> None:
    """Drop approvals and requests that have aged out. Caller holds the lock."""
    cutoff = time.time()
    for token in [t for t, e in _pending.items() if e["expires_at"] < cutoff]:
        del _pending[token]


def is_gated(tool_name: str, kwargs: dict[str, Any] | None = None) -> bool:
    """Whether this call requires human approval before it runs.

    Unknown tools are gated (see :data:`UNGATED_TOOLS`). A tool on the allowlist
    can still be gated for particular arguments -- ``slice_stl`` pointed at an
    explicit ``output_path`` is the case that exists -- so pass ``kwargs``
    whenever they are known. Omitting them answers only "is this tool ever
    exempt", which is what the argument-free callers want.
    """
    if tool_name not in UNGATED_TOOLS:
        return True
    predicate = _CONDITIONALLY_SAFE.get(tool_name)
    if predicate is None:
        return False
    return not predicate(kwargs or {})


def request_confirmation(tool_name: str, kwargs: dict[str, Any]) -> str:
    """Record a pending confirmation for this call and return its token.

    An identical call already awaiting approval in this session reuses its token
    and has its expiry refreshed, so a model retrying in a loop produces one card
    rather than a stack of them whose approvals would each authorise a print.

    The token is for the UI. It is never surfaced to the model -- see
    :func:`describe_pending`, which is what the model is shown instead.
    """
    session = current_session()
    want = _fingerprint(tool_name, kwargs)
    now = time.time()
    with _lock:
        _purge_expired()
        for token, entry in _pending.items():
            if (
                not entry["approved"]
                and entry["session"] == session
                and entry["fingerprint"] == want
            ):
                entry["expires_at"] = now + APPROVAL_TTL_SECONDS
                logger.debug("Reusing pending confirmation for %s", tool_name)
                return token

        token = uuid.uuid4().hex
        _pending[token] = {
            "tool": tool_name,
            "args": dict(kwargs),
            "fingerprint": want,
            "session": session,
            "created_at": now,
            "expires_at": now + APPROVAL_TTL_SECONDS,
            "approved": False,
        }
    logger.info(
        "Printer action %s requires confirmation (token %s...)", tool_name, token[:8]
    )
    return token


def approve(token: str) -> bool:
    """Approve a pending call. Called by the UI on an explicit human action.

    Refuses tokens belonging to another session, so one browser session cannot
    authorise another's print. Returns False for an unknown, expired or foreign
    token rather than raising, so a double-click or a resumed stale page cannot
    take the app down.
    """
    session = current_session()
    with _lock:
        _purge_expired()
        entry = _pending.get(token)
        if entry is None:
            logger.warning("Approval for unknown or expired token %s...", token[:8])
            return False
        if entry["session"] != session:
            logger.warning(
                "Refusing cross-session approval of %s (token %s...)",
                entry["tool"],
                token[:8],
            )
            return False
        entry["approved"] = True
        # Restart the clock. The TTL bounds how long an approval stays spendable;
        # measured from the request it would instead be shared with however long
        # the person took to read the card, so a slow reader's Confirm could land
        # on an already-dead approval and silently do nothing.
        entry["expires_at"] = time.time() + APPROVAL_TTL_SECONDS
        tool = entry["tool"]
    logger.info("Printer action %s approved by user", tool)
    return True


def cancel(token: str) -> None:
    """Discard a pending confirmation (user declined, or the turn moved on)."""
    session = current_session()
    with _lock:
        entry = _pending.get(token)
        if entry is None or entry["session"] != session:
            return
        tool = entry["tool"]
        del _pending[token]
    logger.info("Printer action %s cancelled by user", tool)


def consume_approval(tool_name: str, kwargs: dict[str, Any]) -> bool:
    """Whether this exact call is approved in this session, consuming it if so.

    Single-use on purpose: an approved print that the model repeats -- from a
    retry loop, or a second tool call in the same turn -- asks again rather than
    printing twice.
    """
    session = current_session()
    want = _fingerprint(tool_name, kwargs)
    with _lock:
        _purge_expired()
        for token, entry in list(_pending.items()):
            if (
                entry["approved"]
                and entry["session"] == session
                and entry["fingerprint"] == want
            ):
                del _pending[token]
                logger.info("Consuming approval for %s", tool_name)
                return True
    return False


def pending_confirmations() -> dict[str, dict[str, Any]]:
    """Un-approved pending requests for THIS session, oldest first.

    Scoped so the UI cannot render, and a user cannot approve, a printer action
    requested by somebody else's browser session.
    """
    session = current_session()
    with _lock:
        _purge_expired()
        return {
            token: dict(entry)
            for token, entry in sorted(
                _pending.items(), key=lambda kv: kv[1]["created_at"]
            )
            if not entry["approved"] and entry["session"] == session
        }


def clear_all() -> None:
    """Drop every pending request, across all sessions. For tests and resets."""
    with _lock:
        _pending.clear()


def _format_value(value: Any) -> str:
    """Render one argument for the summary, truncating bulky payloads.

    ``config_ini`` is an entire exported PrusaSlicer bundle; printing it would
    bury the two lines that actually matter (which printer, and whether it
    starts).
    """
    # Flatten newlines before truncating. These values come from an LLM-generated
    # tool call, and a multi-line one would otherwise break a one-line-per-argument
    # summary into something that can be made to look like extra fields -- in the
    # model-facing message as much as in the UI, so it belongs here rather than at
    # either render site.
    text = " ".join(str(value).splitlines())
    limit = 120
    if len(text) > limit:
        return f"{text[:limit]}... ({len(text)} chars)"
    return text


def starts_print(tool_name: str, kwargs: dict[str, Any]) -> bool:
    """Whether this call would put filament on a bed.

    Shared by the model-facing message and the UI card so the two cannot drift:
    the person clicking Confirm must be told at least as clearly as the model is.

    Three cases, because the upstream tools are not uniform. ``slice_and_print``
    defaults ``start_print`` to True and ``upload_gcode`` defaults it to False,
    so the absent-value answer differs per tool. ``send_printer_command`` carries
    the intent in its ``command`` argument instead.
    """
    if tool_name == "send_printer_command":
        return str(kwargs.get("command", "")).strip().upper() in _PRINT_COMMANDS
    if tool_name not in _START_PRINT_DEFAULTS:
        return False
    return bool(kwargs.get("start_print", _START_PRINT_DEFAULTS[tool_name]))


def describe_pending(tool_name: str, kwargs: dict[str, Any]) -> str:
    """The message handed back to the model in place of running the tool.

    States plainly that nothing has happened yet, so the model reports a request
    for confirmation rather than announcing a print it did not start.
    """
    lines = [
        "CONFIRMATION REQUIRED — this action was NOT performed.",
        "",
        f"Tool: {tool_name}",
    ]
    lines.extend(f"  {key}: {_format_value(kwargs[key])}" for key in sorted(kwargs))
    if starts_print(tool_name, kwargs):
        lines.append("")
        lines.append("This would START A PRINT on physical hardware.")
    lines.extend(
        [
            "",
            "Nothing has been sent to the printer. Tell the user what this "
            "would do and ask them to confirm it using the buttons in the "
            "interface. Do not call the tool again until they have confirmed "
            "— an unconfirmed retry is refused again. Do not claim the print "
            "has started, is queued, or is in progress.",
        ]
    )
    return "\n".join(lines)


def guard(tool_name: str, kwargs: dict[str, Any]) -> str | None:
    """Gate one tool call.

    Returns ``None`` when the call may proceed -- either it is not gated, or a
    matching human approval was found and consumed. Otherwise returns the text
    to hand back to the model in place of executing it.

    This is the whole safety property: the caller runs the tool only on ``None``.
    """
    if not is_gated(tool_name, kwargs):
        return None
    if consume_approval(tool_name, kwargs):
        return None
    request_confirmation(tool_name, kwargs)
    return describe_pending(tool_name, kwargs)
