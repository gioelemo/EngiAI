"""The part log as CSV: one row per event, for analysing how people and the agent worked.

Every change to a part is an event (``src.cad.store``): who made it (user,
agent or system), with which model, in which edit mode, from which browser
session and in answer to which message, what changed, and how long it took.
Failed builds, exports and proposals are events too. The columns are fixed,
so files from different sessions concatenate.

Times are UTC with milliseconds. A cell a spreadsheet would read as a formula
(it starts with ``=``, ``+``, ``-`` or ``@``) gets a leading apostrophe; only
the free-text columns can, and a removal in ``diff`` ("- fillet 'x'") is one.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import UTC
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from datetime import datetime

    from src.cad.store import Event, PartStore

COLUMNS = (
    "event_id",
    "timestamp_utc",
    "conversation",
    "part",
    "kind",
    "actor",
    "version",
    "base_version",
    "proposal_id",
    "mode",
    "model",
    "message_id",
    "client_session",
    "summary",
    "diff",
    "changes_json",
    "spec_hash",
    "elapsed_ms",
    "error",
)

_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def events_csv(store: PartStore, conversation_id: str | None = None) -> str:
    """Every event of one conversation, or of all of them, oldest first."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS)
    for event in store.events(conversation_id=conversation_id):
        writer.writerow(_row(event))
    return buffer.getvalue()


def _row(event: Event) -> list[Any]:
    return [
        event.id,
        _timestamp(event.created_at),
        event.conversation_id,
        _blank(event.part_id),
        event.kind,
        event.actor,
        _blank(event.version),
        _blank(event.base_version),
        _blank(event.proposal_id),
        _blank(event.mode),
        _blank(event.model),
        _blank(event.message_id),
        _blank(event.client_session),
        _text(event.summary),
        _text(" | ".join(event.diff or [])),
        _json(event.changes),
        _blank(event.spec_hash),
        _blank(event.elapsed_ms),
        _json(event.error),
    ]


def _timestamp(created_at: datetime) -> str:
    """ISO 8601, UTC, to the millisecond: the stored times are naive UTC."""
    moment = created_at.replace(tzinfo=UTC).isoformat(timespec="milliseconds")
    return moment.replace("+00:00", "Z")


def _blank(value: Any) -> Any:
    return "" if value is None else value


def _text(value: str | None) -> str:
    if not value:
        return ""
    return f"'{value}" if value.startswith(_FORMULA_START) else value


def _json(value: Any) -> str:
    return (
        "" if value is None else json.dumps(value, ensure_ascii=False, sort_keys=True)
    )
