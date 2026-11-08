"""Changing a part, the same way whoever does it: the agent's tools or the part card.

An edit is built before it is stored, so a part never has a version that does
not build; a failure is logged as ``build_failed`` and returned as the
problems. A version is stored only against the version its author saw
(``VersionConflict`` otherwise), and then its preview is written, so the card
can show it at once. Undo and restore copy a stored spec, which built before,
so they only rewrite the preview.

What comes back is an outcome, never an exception, for the caller to put in
its own words: a tool result for the model, an inline message for a person.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.cad.changes import apply_changes
from src.cad.errors import SpecError
from src.cad.spec import load_spec
from src.cad.store import Built, NothingToUndo, VersionConflict

if TYPE_CHECKING:
    from src.cad.store import By, PartStore, Version


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Outcome:
    """What a change did: a new version, or why there is none."""

    version: Version | None = None
    errors: list[str] = field(default_factory=list)
    conflict: VersionConflict | None = None
    unchanged: bool = False  # the changes left the part as it was
    nothing_to_undo: bool = False
    diff: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def write_preview(part_id: str, spec: dict[str, Any], solid: Any = None) -> None:
    """The STL a part card shows; a failure costs only the preview, which is rebuilt later."""
    from src.cad.files import ensure_stl  # noqa: PLC0415

    try:
        ensure_stl(part_id, spec, solid=solid)
    except (SpecError, ValueError, OSError):
        logger.warning("Could not write the preview of part %s", part_id, exc_info=True)


def edit_part(  # noqa: PLR0913
    store: PartStore,
    part_id: str,
    base_version: int,
    changes: list[dict[str, Any]],
    by: By,
    *,
    summary: str | None = None,
) -> Outcome:
    """Apply edit operations to ``base_version``, build the result, and store it."""
    from src.cad.builder import build_part  # noqa: PLC0415

    started = time.perf_counter()
    part = store.part(part_id)
    if part is None:
        msg = f"no part {part_id}"
        raise LookupError(msg)
    if part.current_version != base_version:
        return Outcome(
            conflict=VersionConflict(part_id, base_version, part.current_version)
        )
    current = store.version(part_id, base_version)
    assert current is not None
    try:
        edited = apply_changes(load_spec(current.spec), changes)
        result = build_part(edited)
    except SpecError as e:
        store.log(
            part.conversation_id,
            "build_failed",
            by,
            part_id=part_id,
            base_version=base_version,
            changes=changes,
            summary=summary,
            error=e.as_list(),
            elapsed_ms=_ms(started),
        )
        return Outcome(errors=e.as_list())
    built = Built.of(result)
    if built.spec_hash == current.spec_hash:
        return Outcome(unchanged=True)
    try:
        version = store.change(
            part_id,
            base_version,
            built,
            by,
            changes=changes,
            summary=summary,
            elapsed_ms=_ms(started),
        )
    except VersionConflict as conflict:  # another edit was stored while this one built
        return Outcome(conflict=conflict)
    write_preview(part_id, built.spec, result.solid)
    return Outcome(
        version=version,
        diff=_diff_of(store, part_id, version.version),
        metrics=result.metrics,
        warnings=result.warnings,
    )


def undo_part(store: PartStore, part_id: str, base_version: int, by: By) -> Outcome:
    """Undo the last change, as a new version with the spec from before it."""
    try:
        version = store.undo(part_id, base_version, by)
    except VersionConflict as conflict:
        return Outcome(conflict=conflict)
    except NothingToUndo:
        return Outcome(nothing_to_undo=True)
    write_preview(part_id, version.spec)
    return Outcome(
        version=version,
        diff=_diff_of(store, part_id, version.version),
        metrics=version.metrics,
    )


def restore_part(
    store: PartStore, part_id: str, base_version: int, version: int, by: By
) -> Outcome:
    """A new version with an earlier one's spec."""
    try:
        restored = store.restore(part_id, base_version, version, by)
    except VersionConflict as conflict:
        return Outcome(conflict=conflict)
    write_preview(part_id, restored.spec)
    return Outcome(
        version=restored,
        diff=_diff_of(store, part_id, restored.version),
        metrics=restored.metrics,
    )


def _diff_of(store: PartStore, part_id: str, version: int) -> list[str]:
    """What changed in the event that made ``version``: closing a stale proposal logs after it."""
    made = [e for e in store.events(part_id=part_id) if e.version == version]
    return list(made[-1].diff or []) if made else []


def _ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)
