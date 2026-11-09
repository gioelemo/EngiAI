"""Parts, their versions and every change to them, kept in the chat's database.

The spec stored with each version is the part; its files are a cache
(``files.py``). History is never rewritten: an undo or a restore adds a new
version with an old spec, so the log of who did what stays complete for a
study.

Every change is made against the version its author last saw, its
``base_version``. If the part has moved on since, the change raises
``VersionConflict`` instead of overwriting what happened in between. That is
how the agent is made to re-read a part after the user edited it, rather than
asked to in a prompt.

Proposals are changes the agent made in "propose" mode, waiting for the user.
A part has at most one pending: a newer one supersedes it, and any new version
makes it stale, since it was worked out on a part that no longer exists.

Reads return frozen dataclasses, never ORM rows, so nothing outside can write
through them, or touch them after their session has closed.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, fields
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import update
from sqlalchemy.exc import IntegrityError

from src.cad.changes import diff_specs
from src.cad.spec import load_spec, spec_hash
from src.ui.database import (
    CadDesign,
    CadPart,
    CadPartEvent,
    CadPartVersion,
    CadProposal,
    _utc_now,
)

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from src.cad.builder import BuildResult
    from src.cad.designs import Design
    from src.ui.database import DatabaseManager

# Events that change what the part is, as the agent must be told when a user did them.
PART_CHANGES = ("create", "edit", "undo", "restore", "accept", "reject")


class VersionConflict(Exception):  # noqa: N818 -- reads as what happened
    """The part is no longer at the version a change was based on."""

    def __init__(self, part_id: str, base_version: int, current_version: int) -> None:
        self.part_id = part_id
        self.base_version = base_version
        self.current_version = current_version
        super().__init__(
            f"part {part_id} is at v{current_version}, not v{base_version}"
        )


class NothingToUndo(Exception):  # noqa: N818
    """The part is back at its first version."""


class ProposalClosed(Exception):  # noqa: N818
    """The proposal was accepted, rejected, superseded or went stale already."""

    def __init__(self, proposal_id: int, status: str) -> None:
        self.status = status
        super().__init__(f"proposal {proposal_id} is {status}")


# --- What callers hand in -----------------------------------------------------------------


@dataclass(frozen=True)
class Built:
    """A spec that was built, with what the build measured; what a version stores."""

    spec: dict[str, Any]
    spec_hash: str
    geometry_key: str
    metrics: dict[str, Any]

    @classmethod
    def of(cls, result: BuildResult) -> Built:
        from src.cad.builder import cad_geometry_key  # noqa: PLC0415

        spec = result.resolved.spec
        return cls(
            spec.model_dump(mode="json"),
            spec_hash(spec),
            cad_geometry_key(result.resolved),
            result.metrics,
        )


@dataclass(frozen=True)
class By:
    """Who made a change, and in what setting, for the log."""

    actor: str  # "user", "agent" or "system"
    model: str | None = None
    mode: str | None = None  # the edit mode in force: "apply" or "propose"
    message_id: int | None = None
    client_session: str | None = None


SYSTEM = By("system")


# --- What reads return --------------------------------------------------------------------


@dataclass(frozen=True)
class Part:
    id: str
    conversation_id: str
    name: str
    current_version: int
    created_by: str
    agent_synced_event_id: int | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class Version:
    part_id: str
    version: int
    origin: str
    parent_version: int | None
    restores_version: int | None
    spec: dict[str, Any]
    spec_hash: str
    geometry_key: str
    metrics: dict[str, Any]
    actor: str
    approved_by: str | None
    created_at: datetime


@dataclass(frozen=True)
class Event:
    id: int
    conversation_id: str
    part_id: str | None
    kind: str
    actor: str
    version: int | None
    base_version: int | None
    proposal_id: int | None
    changes: Any
    diff: list[str] | None
    summary: str | None
    error: Any
    mode: str | None
    model: str | None
    message_id: int | None
    client_session: str | None
    elapsed_ms: int | None
    spec_hash: str | None
    created_at: datetime


@dataclass(frozen=True)
class Proposal:
    id: int
    part_id: str
    conversation_id: str
    base_version: int
    spec: dict[str, Any]
    spec_hash: str
    geometry_key: str
    metrics: dict[str, Any]
    changes: Any
    diff: list[str] | None
    summary: str | None
    status: str
    model: str | None
    resolved_by: str | None
    created_at: datetime
    resolved_at: datetime | None


def _view(cls: type[Any], row: Any) -> Any:
    return cls(**{f.name: getattr(row, f.name) for f in fields(cls)})


def _diff(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    return diff_specs(load_spec(old), load_spec(new))


class PartStore:
    """Reads and writes parts through a ``DatabaseManager``'s sessions."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self._session = db.get_session

    # --- Writing

    def create(
        self,
        conversation_id: str,
        built: Built,
        by: By,
        *,
        summary: str | None = None,
        elapsed_ms: int | None = None,
    ) -> tuple[Part, Version]:
        """A new part at v1."""
        part_id = uuid.uuid4().hex
        with self._session() as session:
            session.add(
                CadPart(
                    id=part_id,
                    conversation_id=conversation_id,
                    name=built.spec["name"],
                    current_version=1,
                    created_by=by.actor,
                )
            )
            session.add(_version_row(part_id, 1, "create", built, by.actor))
            self._event(
                session,
                conversation_id,
                "create",
                by,
                part_id=part_id,
                version=1,
                summary=summary,
                elapsed_ms=elapsed_ms,
                spec_hash=built.spec_hash,
            )
            session.commit()
        return self._part_and_version(part_id, 1)

    def change(  # noqa: PLR0913
        self,
        part_id: str,
        base_version: int,
        built: Built,
        by: By,
        *,
        changes: Any = None,
        summary: str | None = None,
        elapsed_ms: int | None = None,
    ) -> Version:
        """A new version from an edit of ``base_version``; VersionConflict if it moved on."""
        with self._session() as session:
            version = self._add_version(
                session,
                part_id,
                base_version,
                built,
                origin="edit",
                actor=by.actor,
                event_by=by,
                changes=changes,
                summary=summary,
                elapsed_ms=elapsed_ms,
            )
            session.commit()
        return self._version(part_id, version)

    def undo(self, part_id: str, base_version: int, by: By) -> Version:
        """A new version with the spec from before the last change.

        Undoing an undo goes further back rather than redoing, as an undo
        button does: v3 undone gives v2's spec as v4, and v4 undone gives v1's.
        """
        with self._session() as session:
            self._locked_part(session, part_id, base_version)  # a conflict comes first
            target = self._undo_target(session, part_id, base_version)
            if target is None:
                raise NothingToUndo(part_id)
            version = self._copy(session, part_id, base_version, target, "undo", by)
            session.commit()
        return self._version(part_id, version)

    def restore(self, part_id: str, base_version: int, version: int, by: By) -> Version:
        """A new version with an earlier version's spec; undoing it returns to ``base_version``."""
        with self._session() as session:
            new = self._copy(session, part_id, base_version, version, "restore", by)
            session.commit()
        return self._version(part_id, new)

    def propose(  # noqa: PLR0913
        self,
        part_id: str,
        base_version: int,
        built: Built,
        by: By,
        *,
        changes: Any = None,
        summary: str | None = None,
        elapsed_ms: int | None = None,
    ) -> Proposal:
        """A pending change for the user to decide on; supersedes one already pending."""
        with self._session() as session:
            part = self._locked_part(session, part_id, base_version)
            current = self._version_row(session, part_id, base_version)
            for old in self._pending(session, part_id):
                self._close(session, old, "superseded", SYSTEM, "supersede")
            diff = _diff(current.spec, built.spec)  # type: ignore[arg-type]
            proposal = CadProposal(
                part_id=part_id,
                conversation_id=part.conversation_id,
                base_version=base_version,
                spec=built.spec,
                spec_hash=built.spec_hash,
                geometry_key=built.geometry_key,
                metrics=built.metrics,
                changes=changes,
                diff=diff,
                summary=summary,
                status="pending",
                model=by.model,
            )
            session.add(proposal)
            session.flush()
            self._event(
                session,
                str(part.conversation_id),
                "propose",
                by,
                part_id=part_id,
                base_version=base_version,
                proposal_id=int(proposal.id),
                changes=changes,
                diff=diff,
                summary=summary,
                elapsed_ms=elapsed_ms,
                spec_hash=built.spec_hash,
            )
            session.commit()
            proposal_id = int(proposal.id)
        return self._proposal(proposal_id)

    def accept(self, proposal_id: int, by: By) -> Version:
        """The proposal as a new version, written by the agent and approved by ``by``.

        ProposalClosed if it is no longer pending. If the part moved on since it
        was proposed, it is marked stale and VersionConflict raised.
        """
        with self._session() as session:
            proposal = self._open_proposal(session, proposal_id)
            part_id = str(proposal.part_id)
            part = session.get(CadPart, part_id)
            if part is None or part.current_version != proposal.base_version:
                self._close(session, proposal, "stale", SYSTEM, "stale")
                session.commit()
                raise VersionConflict(
                    part_id,
                    int(proposal.base_version),
                    int(part.current_version) if part else 0,
                )
            built = Built(
                proposal.spec,  # type: ignore[arg-type]
                str(proposal.spec_hash),
                str(proposal.geometry_key),
                proposal.metrics,  # type: ignore[arg-type]
            )
            proposal.status = "accepted"  # type: ignore[assignment]
            proposal.resolved_by = by.actor  # type: ignore[assignment]
            proposal.resolved_at = _utc_now()  # type: ignore[assignment]
            version = self._add_version(
                session,
                part_id,
                int(proposal.base_version),
                built,
                origin="accept",
                actor="agent",
                approved_by=by.actor,
                event_by=By(
                    by.actor,
                    model=proposal.model,  # type: ignore[arg-type]
                    mode=by.mode,
                    message_id=by.message_id,
                    client_session=by.client_session,
                ),
                proposal_id=proposal_id,
                changes=proposal.changes,
                summary=proposal.summary,  # type: ignore[arg-type]
            )
            session.commit()
        return self._version(part_id, version)

    def reject(self, proposal_id: int, by: By) -> Proposal:
        """The proposal, closed without a change; ProposalClosed if it was not pending."""
        with self._session() as session:
            proposal = self._open_proposal(session, proposal_id)
            self._close(session, proposal, "rejected", by, "reject")
            session.commit()
        return self._proposal(proposal_id)

    def log(  # noqa: PLR0913
        self,
        conversation_id: str,
        kind: str,
        by: By,
        *,
        part_id: str | None = None,
        version: int | None = None,
        base_version: int | None = None,
        changes: Any = None,
        summary: str | None = None,
        error: Any = None,
        elapsed_ms: int | None = None,
    ) -> int:
        """An event that changes no version, such as a failed build or an export."""
        with self._session() as session:
            event = self._event(
                session,
                conversation_id,
                kind,
                by,
                part_id=part_id,
                version=version,
                base_version=base_version,
                changes=changes,
                summary=summary,
                error=error,
                elapsed_ms=elapsed_ms,
            )
            session.commit()
            return int(event.id)

    def mark_agent_synced(self, part_id: str, event_id: int) -> None:
        """The agent has been told about everything up to ``event_id``."""
        with self._session() as session:
            session.execute(
                update(CadPart)
                .where(CadPart.id == part_id)
                .values(agent_synced_event_id=event_id)
            )
            session.commit()

    def add_design(
        self,
        conversation_id: str,
        array: Any,
        problem: str,
        *,
        conditions: dict[str, Any] | None = None,
        source_path: str | None = None,
    ) -> str:
        """Keep a copy of an optimized design for parts to be built from; its id.

        ValueError if it is not a design a part can be made of. Storing the
        same design again in a conversation returns the same id.
        """
        from src.cad.designs import check_design, design_id, encode  # noqa: PLC0415

        checked = check_design(array, problem)
        key = design_id(checked)
        with self._session() as session:
            exists = (
                session.query(CadDesign.id)
                .filter_by(conversation_id=conversation_id, design_id=key)
                .first()
            )
            if exists is None:
                session.add(
                    CadDesign(
                        conversation_id=conversation_id,
                        design_id=key,
                        problem=problem,
                        data=encode(checked),
                        conditions=conditions,
                        source_path=source_path,
                    )
                )
                session.commit()
        return key

    def design(self, design_id: str) -> Design | None:
        """A stored design by its id, from whichever conversation stored it."""
        from src.cad.designs import Design, decode  # noqa: PLC0415

        with self._session() as session:
            row = session.query(CadDesign).filter_by(design_id=design_id).first()
            if row is None:
                return None
            return Design(
                str(row.design_id),
                str(row.problem),
                decode(row.data),  # type: ignore[arg-type]
                row.conditions,  # type: ignore[arg-type]
                row.source_path,  # type: ignore[arg-type]
            )

    def attach_message(
        self,
        event_ids: list[int],
        *,
        message_id: int | None,
        client_session: str | None = None,
    ) -> None:
        """Link events to the answer that reports them, once that answer is saved."""
        if not event_ids:
            return
        with self._session() as session:
            session.execute(
                update(CadPartEvent)
                .where(CadPartEvent.id.in_(event_ids))
                .values(message_id=message_id, client_session=client_session)
            )
            session.commit()

    # --- Reading

    def last_event_id(self, conversation_id: str) -> int:
        """The newest event's id in the conversation, 0 if there is none."""
        with self._session() as session:
            row = (
                session.query(CadPartEvent.id)
                .filter_by(conversation_id=conversation_id)
                .order_by(CadPartEvent.id.desc())
                .first()
            )
            return int(row[0]) if row else 0

    def events_after(self, conversation_id: str, event_id: int) -> list[Event]:
        """The conversation's events newer than ``event_id``, oldest first."""
        with self._session() as session:
            rows = (
                session.query(CadPartEvent)
                .filter(
                    CadPartEvent.conversation_id == conversation_id,
                    CadPartEvent.id > event_id,  # type: ignore[arg-type]
                )
                .order_by(CadPartEvent.id)
                .all()
            )
            return [_view(Event, row) for row in rows]

    def part(self, part_id: str) -> Part | None:
        with self._session() as session:
            row = session.get(CadPart, part_id)
            return _view(Part, row) if row else None

    def parts(self, conversation_id: str) -> list[Part]:
        with self._session() as session:
            rows = (
                session.query(CadPart)
                .filter_by(conversation_id=conversation_id)
                .order_by(CadPart.created_at, CadPart.id)
                .all()
            )
            return [_view(Part, row) for row in rows]

    def version(self, part_id: str, version: int | None = None) -> Version | None:
        """One version of the part, its current one by default."""
        with self._session() as session:
            if version is None:
                part = session.get(CadPart, part_id)
                if part is None:
                    return None
                version = int(part.current_version)
            row = (
                session.query(CadPartVersion)
                .filter_by(part_id=part_id, version=version)
                .first()
            )
            return _view(Version, row) if row else None

    def versions(self, part_id: str) -> list[Version]:
        with self._session() as session:
            rows = (
                session.query(CadPartVersion)
                .filter_by(part_id=part_id)
                .order_by(CadPartVersion.version)
                .all()
            )
            return [_view(Version, row) for row in rows]

    def events(
        self, *, conversation_id: str | None = None, part_id: str | None = None
    ) -> list[Event]:
        """Events in the order they happened, for one conversation, one part, or all."""
        with self._session() as session:
            query = session.query(CadPartEvent)
            if conversation_id is not None:
                query = query.filter_by(conversation_id=conversation_id)
            if part_id is not None:
                query = query.filter_by(part_id=part_id)
            return [_view(Event, row) for row in query.order_by(CadPartEvent.id).all()]

    def proposal(self, proposal_id: int) -> Proposal | None:
        with self._session() as session:
            row = session.get(CadProposal, proposal_id)
            return _view(Proposal, row) if row else None

    def pending_proposal(self, part_id: str) -> Proposal | None:
        with self._session() as session:
            rows = self._pending(session, part_id)
            return _view(Proposal, rows[0]) if rows else None

    def can_undo(self, part_id: str) -> bool:
        return self.undo_target(part_id) is not None

    def undo_target(self, part_id: str) -> int | None:
        """The version an undo of the current one brings back, if there is one."""
        with self._session() as session:
            part = session.get(CadPart, part_id)
            if part is None:
                return None
            return self._undo_target(session, part_id, int(part.current_version))

    def unsynced_user_changes(self, part_id: str) -> list[Event]:
        """What the user did to the part since the agent was last told."""
        with self._session() as session:
            part = session.get(CadPart, part_id)
            if part is None:
                return []
            rows = (
                session.query(CadPartEvent)
                .filter(
                    CadPartEvent.part_id == part_id,
                    CadPartEvent.actor == "user",
                    CadPartEvent.kind.in_(PART_CHANGES),
                    CadPartEvent.id > int(part.agent_synced_event_id or 0),  # type: ignore[arg-type]
                )
                .order_by(CadPartEvent.id)
                .all()
            )
            return [_view(Event, row) for row in rows]

    # --- Internals

    def _part_and_version(self, part_id: str, version: int) -> tuple[Part, Version]:
        part = self.part(part_id)
        assert part is not None
        return part, self._version(part_id, version)

    def _version(self, part_id: str, version: int) -> Version:
        view = self.version(part_id, version)
        assert view is not None
        return view

    def _proposal(self, proposal_id: int) -> Proposal:
        view = self.proposal(proposal_id)
        assert view is not None
        return view

    @staticmethod
    def _locked_part(session: Session, part_id: str, base_version: int) -> CadPart:
        part = session.get(CadPart, part_id)
        if part is None:
            msg = f"no part {part_id}"
            raise LookupError(msg)
        if part.current_version != base_version:
            raise VersionConflict(part_id, base_version, int(part.current_version))
        return part

    @staticmethod
    def _version_row(session: Session, part_id: str, version: int) -> CadPartVersion:
        row = (
            session.query(CadPartVersion)
            .filter_by(part_id=part_id, version=version)
            .first()
        )
        if row is None:
            msg = f"part {part_id} has no v{version}"
            raise LookupError(msg)
        return row

    @staticmethod
    def _pending(session: Session, part_id: str) -> list[CadProposal]:
        return (
            session.query(CadProposal)
            .filter_by(part_id=part_id, status="pending")
            .order_by(CadProposal.id)
            .all()
        )

    def _open_proposal(self, session: Session, proposal_id: int) -> CadProposal:
        proposal = session.get(CadProposal, proposal_id)
        if proposal is None:
            msg = f"no proposal {proposal_id}"
            raise LookupError(msg)
        if proposal.status != "pending":
            raise ProposalClosed(proposal_id, str(proposal.status))
        return proposal

    def _undo_target(self, session: Session, part_id: str, version: int) -> int | None:
        """The version whose spec an undo of ``version`` brings back, if any."""
        row = self._version_row(session, part_id, version)
        while row.origin == "undo":
            row = self._version_row(session, part_id, int(row.restores_version))  # type: ignore[arg-type]
        return int(row.parent_version) if row.parent_version is not None else None

    def _copy(  # noqa: PLR0913
        self,
        session: Session,
        part_id: str,
        base_version: int,
        source: int,
        origin: str,
        by: By,
    ) -> int:
        row = self._version_row(session, part_id, source)
        built = Built(
            row.spec,  # type: ignore[arg-type]
            str(row.spec_hash),
            str(row.geometry_key),
            row.metrics,  # type: ignore[arg-type]
        )
        return self._add_version(
            session,
            part_id,
            base_version,
            built,
            origin=origin,
            actor=by.actor,
            event_by=by,
            restores_version=source,
            summary=f"{origin} to v{source}",
        )

    def _add_version(  # noqa: PLR0913
        self,
        session: Session,
        part_id: str,
        base_version: int,
        built: Built,
        *,
        origin: str,
        actor: str,
        event_by: By,
        restores_version: int | None = None,
        approved_by: str | None = None,
        proposal_id: int | None = None,
        changes: Any = None,
        summary: str | None = None,
        elapsed_ms: int | None = None,
    ) -> int:
        part = self._locked_part(session, part_id, base_version)
        previous = self._version_row(session, part_id, base_version)
        version = base_version + 1
        # The compare-and-swap: another writer that read the same version loses here.
        moved = session.execute(
            update(CadPart)
            .where(CadPart.id == part_id, CadPart.current_version == base_version)
            .values(
                current_version=version, name=built.spec["name"], updated_at=_utc_now()
            )
        )
        if moved.rowcount != 1:  # type: ignore[attr-defined]
            session.rollback()
            current = self.part(part_id)
            raise VersionConflict(
                part_id, base_version, current.current_version if current else 0
            )
        row = _version_row(part_id, version, origin, built, actor)
        row.parent_version = base_version  # type: ignore[assignment]
        row.restores_version = restores_version  # type: ignore[assignment]
        row.approved_by = approved_by  # type: ignore[assignment]
        session.add(row)
        try:
            session.flush()
        except IntegrityError:
            session.rollback()
            current = self.part(part_id)
            raise VersionConflict(
                part_id, base_version, current.current_version if current else 0
            ) from None
        diff = _diff(previous.spec, built.spec)  # type: ignore[arg-type]
        self._event(
            session,
            str(part.conversation_id),
            origin,
            event_by,
            part_id=part_id,
            version=version,
            base_version=base_version,
            proposal_id=proposal_id,
            changes=changes,
            diff=diff,
            summary=summary,
            elapsed_ms=elapsed_ms,
            spec_hash=built.spec_hash,
        )
        for stale in self._pending(session, part_id):
            if proposal_id is None or stale.id != proposal_id:
                self._close(session, stale, "stale", SYSTEM, "stale")
        return version

    def _close(
        self,
        session: Session,
        proposal: CadProposal,
        status: str,
        by: By,
        kind: str,
    ) -> None:
        proposal.status = status  # type: ignore[assignment]
        proposal.resolved_by = by.actor  # type: ignore[assignment]
        proposal.resolved_at = _utc_now()  # type: ignore[assignment]
        self._event(
            session,
            str(proposal.conversation_id),
            kind,
            by,
            part_id=str(proposal.part_id),
            base_version=int(proposal.base_version),
            proposal_id=int(proposal.id),
        )

    @staticmethod
    def _event(  # noqa: PLR0913
        session: Session,
        conversation_id: str,
        kind: str,
        by: By,
        *,
        part_id: str | None = None,
        version: int | None = None,
        base_version: int | None = None,
        proposal_id: int | None = None,
        changes: Any = None,
        diff: list[str] | None = None,
        summary: str | None = None,
        error: Any = None,
        elapsed_ms: int | None = None,
        spec_hash: str | None = None,
    ) -> CadPartEvent:
        event = CadPartEvent(
            conversation_id=conversation_id,
            part_id=part_id,
            kind=kind,
            actor=by.actor,
            version=version,
            base_version=base_version,
            proposal_id=proposal_id,
            changes=changes,
            diff=diff,
            summary=summary,
            error=error,
            mode=by.mode,
            model=by.model,
            message_id=by.message_id,
            client_session=by.client_session,
            elapsed_ms=elapsed_ms,
            spec_hash=spec_hash,
        )
        session.add(event)
        session.flush()
        return event


def _version_row(
    part_id: str, version: int, origin: str, built: Built, actor: str
) -> CadPartVersion:
    return CadPartVersion(
        part_id=part_id,
        version=version,
        origin=origin,
        spec=built.spec,
        spec_hash=built.spec_hash,
        geometry_key=built.geometry_key,
        metrics=built.metrics,
        actor=actor,
    )
