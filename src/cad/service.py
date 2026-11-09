"""Changing a part, the same way whoever does it: the agent's tools or the part card.

An edit is built before it is stored, so a part never has a version that does
not build; a failure is logged as ``build_failed`` and returned as the
problems. A version is stored only against the version its author saw
(``VersionConflict`` otherwise), and then its preview is written, so the card
can show it at once. Undo and restore copy a stored spec, which built before,
so they only rewrite the preview.

In "propose" mode the agent's edits and undos are built the same way and
stored as a proposal instead (``propose_edit``, ``propose_undo``), which the
user accepts or rejects in the part card.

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
from src.cad.store import Built, NothingToUndo, ProposalClosed, VersionConflict

if TYPE_CHECKING:
    from src.cad.builder import BuildResult
    from src.cad.designs import DesignSource
    from src.cad.store import By, PartStore, Proposal, Version


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Outcome:
    """What a change did: a new version, or why there is none."""

    version: Version | None = None
    proposal: Proposal | None = None  # a change proposed rather than made
    errors: list[str] = field(default_factory=list)
    conflict: VersionConflict | None = None
    unchanged: bool = False  # the changes left the part as it was
    nothing_to_undo: bool = False
    closed: str | None = None  # how a proposal that cannot be decided was closed
    diff: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def write_preview(
    part_id: str,
    spec: dict[str, Any],
    solid: Any = None,
    designs: DesignSource | None = None,
) -> None:
    """The STL a part card shows; a failure costs only the preview, which is rebuilt later."""
    from src.cad.files import ensure_stl  # noqa: PLC0415

    try:
        ensure_stl(part_id, spec, solid=solid, designs=designs)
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
    started = time.perf_counter()
    built, result, refused = _build_edit(
        store, part_id, base_version, changes, by, summary, started
    )
    if refused is not None:
        return refused
    assert built is not None and result is not None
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


def propose_edit(  # noqa: PLR0913
    store: PartStore,
    part_id: str,
    base_version: int,
    changes: list[dict[str, Any]],
    by: By,
    *,
    summary: str | None = None,
) -> Outcome:
    """Build an edit as ``edit_part`` does, and leave it for the user to decide on."""
    started = time.perf_counter()
    built, result, refused = _build_edit(
        store, part_id, base_version, changes, by, summary, started
    )
    if refused is not None:
        return refused
    assert built is not None and result is not None
    try:
        proposal = store.propose(
            part_id,
            base_version,
            built,
            by,
            changes=changes,
            summary=summary,
            elapsed_ms=_ms(started),
        )
    except VersionConflict as conflict:
        return Outcome(conflict=conflict)
    write_preview(part_id, built.spec, result.solid)  # for the card's preview of it
    return Outcome(
        proposal=proposal,
        diff=list(proposal.diff or []),
        metrics=result.metrics,
        warnings=result.warnings,
    )


def _build_edit(  # noqa: PLR0913
    store: PartStore,
    part_id: str,
    base_version: int,
    changes: list[dict[str, Any]],
    by: By,
    summary: str | None,
    started: float,
) -> tuple[Built | None, BuildResult | None, Outcome | None]:
    """(what was built, its build, or why nothing should be stored)."""
    from src.cad.builder import build_part  # noqa: PLC0415

    part = store.part(part_id)
    if part is None:
        msg = f"no part {part_id}"
        raise LookupError(msg)
    if part.current_version != base_version:
        conflict = VersionConflict(part_id, base_version, part.current_version)
        return None, None, Outcome(conflict=conflict)
    current = store.version(part_id, base_version)
    assert current is not None
    try:
        edited = apply_changes(load_spec(current.spec), changes)
        result = build_part(edited, store)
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
        return None, None, Outcome(errors=e.as_list())
    built = Built.of(result)
    if built.spec_hash == current.spec_hash:
        return None, None, Outcome(unchanged=True)
    return built, result, None


def undo_part(store: PartStore, part_id: str, base_version: int, by: By) -> Outcome:
    """Undo the last change, as a new version with the spec from before it."""
    try:
        version = store.undo(part_id, base_version, by)
    except VersionConflict as conflict:
        return Outcome(conflict=conflict)
    except NothingToUndo:
        return Outcome(nothing_to_undo=True)
    write_preview(part_id, version.spec, designs=store)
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
    write_preview(part_id, restored.spec, designs=store)
    return Outcome(
        version=restored,
        diff=_diff_of(store, part_id, restored.version),
        metrics=restored.metrics,
    )


def propose_undo(store: PartStore, part_id: str, base_version: int, by: By) -> Outcome:
    """Propose going back to the version before the last change."""
    part = store.part(part_id)
    if part is None:
        msg = f"no part {part_id}"
        raise LookupError(msg)
    if part.current_version != base_version:
        return Outcome(
            conflict=VersionConflict(part_id, base_version, part.current_version)
        )
    target = store.undo_target(part_id)
    if target is None:
        return Outcome(nothing_to_undo=True)
    earlier = store.version(part_id, target)
    assert earlier is not None
    built = Built(
        earlier.spec, earlier.spec_hash, earlier.geometry_key, earlier.metrics
    )
    try:
        proposal = store.propose(
            part_id, base_version, built, by, summary=f"undo to v{target}"
        )
    except VersionConflict as conflict:
        return Outcome(conflict=conflict)
    return Outcome(
        proposal=proposal, diff=list(proposal.diff or []), metrics=earlier.metrics
    )


def accept_proposal(store: PartStore, proposal_id: int, by: By) -> Outcome:
    """The proposal as a new version, or why it can no longer be accepted."""
    proposal = store.proposal(proposal_id)
    if proposal is None:
        msg = f"no proposal {proposal_id}"
        raise LookupError(msg)
    try:
        version = store.accept(proposal_id, by)
    except ProposalClosed as closed:
        return Outcome(closed=closed.status)
    except VersionConflict as conflict:  # the part moved on: it is stale now
        return Outcome(conflict=conflict, closed="stale")
    write_preview(proposal.part_id, version.spec, designs=store)
    return Outcome(
        version=version,
        diff=_diff_of(store, proposal.part_id, version.version),
        metrics=version.metrics,
    )


def reject_proposal(store: PartStore, proposal_id: int, by: By) -> Outcome:
    try:
        proposal = store.reject(proposal_id, by)
    except ProposalClosed as closed:
        return Outcome(closed=closed.status)
    return Outcome(proposal=proposal)


def _diff_of(store: PartStore, part_id: str, version: int) -> list[str]:
    """What changed in the event that made ``version``: closing a stale proposal logs after it."""
    made = [e for e in store.events(part_id=part_id) if e.version == version]
    return list(made[-1].diff or []) if made else []


def _ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)
