"""Human-in-the-loop gate for printer actions that move real hardware.

The Prusa tools are not enumerated anywhere in EngiAI: ``PrusaAgent._create_tools``
calls :func:`src.tools.mcp_tools.load_mcp_tools`, which wraps *every* tool the MCP
server advertises. A tool added server-side therefore becomes callable by the LLM
with no change here and no review -- which is how ``slice_and_print`` (and, before
it, ``upload_gcode``'s ``start_print=True`` default) arrived already able to start
a print from a chat message.

This module refuses those calls by default. A gated call does not reach the MCP
server until a human has approved that exact call; the model is handed a message
saying so. Approval is deliberately *not* something the model can express: it is
granted by :func:`approve`, called from the UI, and the model never sees a token.
A model that keeps retrying keeps getting refused.

Default-deny also means the gate holds where there is no UI at all -- benchmark
runs, headless scripts, tests -- because nothing there ever calls :func:`approve`.

Approvals are single-use and bound to a fingerprint of the call, so confirming a
print of one file cannot be replayed to print a different one, and they expire so
a confirmation left open in an abandoned tab does not authorise a print an hour
later.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from typing import Any

logger = logging.getLogger(__name__)

# Tools that move hardware, consume filament, or destroy data. Gated regardless
# of arguments: `upload_gcode` and `slice_and_print` both default start_print to
# True, `send_printer_command` can carry START_PRINT (among others), and
# `delete_printer_file` is irreversible. Read-only tools (get_printers,
# get_printer_status, ...) and the local-only `slice_stl` are deliberately absent
# -- gating those would put a prompt in front of "is the printer busy?".
GATED_TOOLS: frozenset[str] = frozenset(
    {
        "slice_and_print",
        "upload_gcode",
        "send_printer_command",
        "delete_printer_file",
    }
)

# How long an unused approval stays valid. Long enough to read the summary and
# walk to the printer; short enough that a stale browser tab is not a licence.
APPROVAL_TTL_SECONDS = 300

# token -> {"tool", "args", "fingerprint", "created_at", "expires_at", "approved"}
_pending: dict[str, dict[str, Any]] = {}


def _fingerprint(tool_name: str, kwargs: dict[str, Any]) -> str:
    """Stable digest of a specific call, so an approval cannot be replayed.

    ``default=str`` keeps un-JSON-able arguments from raising: the digest only
    has to be stable and collision-resistant for realistic inputs, not to round
    trip. Keys are sorted so argument order never changes the fingerprint.
    """
    blob = json.dumps({"tool": tool_name, "args": kwargs}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _purge_expired(now: float | None = None) -> None:
    """Drop approvals and requests that have aged out."""
    cutoff = now if now is not None else time.time()
    for token in [t for t, e in _pending.items() if e["expires_at"] < cutoff]:
        del _pending[token]


def is_gated(tool_name: str) -> bool:
    """Whether ``tool_name`` requires human approval before it runs."""
    return tool_name in GATED_TOOLS


def request_confirmation(tool_name: str, kwargs: dict[str, Any]) -> str:
    """Record a pending confirmation for this call and return its token.

    The token is for the UI. It is never surfaced to the model -- see
    :func:`describe_pending`, which is what the model is shown instead.
    """
    _purge_expired()
    token = uuid.uuid4().hex
    now = time.time()
    _pending[token] = {
        "tool": tool_name,
        "args": dict(kwargs),
        "fingerprint": _fingerprint(tool_name, kwargs),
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

    Returns False for an unknown or expired token rather than raising, so a
    double-click or a resumed stale page cannot take the app down.
    """
    _purge_expired()
    entry = _pending.get(token)
    if entry is None:
        logger.warning("Approval for unknown or expired token %s...", token[:8])
        return False
    entry["approved"] = True
    logger.info("Printer action %s approved by user", entry["tool"])
    return True


def cancel(token: str) -> None:
    """Discard a pending confirmation (user declined, or the turn moved on)."""
    entry = _pending.pop(token, None)
    if entry is not None:
        logger.info("Printer action %s cancelled by user", entry["tool"])


def consume_approval(tool_name: str, kwargs: dict[str, Any]) -> bool:
    """Whether this exact call is approved, consuming the approval if so.

    Single-use on purpose: an approved print that the model repeats -- whether
    from a retry loop or a second tool call in the same turn -- asks again
    rather than printing twice.
    """
    _purge_expired()
    want = _fingerprint(tool_name, kwargs)
    for token, entry in list(_pending.items()):
        if entry["approved"] and entry["fingerprint"] == want:
            del _pending[token]
            logger.info("Consuming approval for %s", tool_name)
            return True
    return False


def pending_confirmations() -> dict[str, dict[str, Any]]:
    """Un-approved pending requests, newest last. For the UI to render."""
    _purge_expired()
    return {
        token: dict(entry)
        for token, entry in sorted(_pending.items(), key=lambda kv: kv[1]["created_at"])
        if not entry["approved"]
    }


def clear_all() -> None:
    """Drop every pending request. Used between tests and on session reset."""
    _pending.clear()


def _format_value(value: Any) -> str:
    """Render one argument for the summary, truncating bulky payloads.

    ``config_ini`` is an entire exported PrusaSlicer bundle; printing it would
    bury the two lines that actually matter (which printer, and whether it
    starts).
    """
    text = str(value)
    limit = 120
    if len(text) > limit:
        return f"{text[:limit]}... ({len(text)} chars)"
    return text


def starts_print(tool_name: str, kwargs: dict[str, Any]) -> bool:
    """Whether this call would put filament on a bed.

    Shared by the model-facing message and the UI card so the two cannot drift:
    the person clicking Confirm must be told at least as clearly as the model is.
    ``start_print`` defaults to True in both upstream tools, so a call that omits
    it entirely still counts -- absent means yes, not no.
    """
    if tool_name not in {"slice_and_print", "upload_gcode"}:
        return False
    return bool(kwargs.get("start_print", True))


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
    if not is_gated(tool_name):
        return None
    if consume_approval(tool_name, kwargs):
        return None
    request_confirmation(tool_name, kwargs)
    return describe_pending(tool_name, kwargs)
