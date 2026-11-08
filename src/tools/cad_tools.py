"""The CAD agent's tools: create, read, edit, undo and export parametric parts.

A tool never raises out to the agent and never builds what it cannot store:
a spec that fails is logged as ``build_failed`` and comes back as the list of
problems to fix, and nothing else changes. Results are JSON, compact, and say
what happened in words a model repeats faithfully. The full spec appears only
in ``get_cad_part``, the call an edit must start from.

Parts belong to a conversation: the agent carries the conversation's id, set by
the supervisor before each delegation, and a part from another conversation is
treated as unknown. Every change names the version it was based on, so an edit
worked out before the user changed the part is refused with what changed, not
applied over it.

No result may contain the word "watertight": the benchmark's output scorer
takes the last tool message containing it to be the STL export's.
"""

from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING, Any, Protocol

from langchain_core.tools import BaseTool, tool

from src.cad.changes import apply_changes, diff_specs
from src.cad.errors import SpecError
from src.cad.spec import load_spec
from src.cad.store import (
    Built,
    By,
    NothingToUndo,
    Part,
    PartStore,
    VersionConflict,
)
from src.cad.templates import template_spec

if TYPE_CHECKING:
    from src.cad.builder import BuildResult

logger = logging.getLogger(__name__)

# How far back a part's history goes in get_cad_part.
_HISTORY = 6


class CADContext(Protocol):
    """What the tools need from the agent that holds them."""

    conversation_id: str | None
    model_name: str

    @property
    def store(self) -> PartStore: ...

    @property
    def edit_mode(self) -> str: ...


def _result(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _failure(errors: list[str], retry: str) -> str:
    return _result(
        {
            "success": False,
            "errors": errors,
            "next": f"Fix exactly these problems and call {retry} again.",
        }
    )


def _numbers(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: metrics[key]
        for key in ("size_mm", "volume_mm3", "mass_g", "material")
        if key in metrics
    }


def _free_parameters(spec: dict[str, Any]) -> dict[str, Any]:
    """The dimensions the user can edit, by name."""
    return {
        name: parameter["value"]
        for name, parameter in spec.get("parameters", {}).items()
        if parameter.get("value") is not None
    }


def create_cad_tools(agent: CADContext) -> list[BaseTool]:  # noqa: PLR0915 -- one closure per tool
    """The tools, bound to ``agent`` for its conversation, store and model."""

    def by() -> By:
        return By("agent", model=agent.model_name, mode=agent.edit_mode)

    def conversation() -> str:
        if not agent.conversation_id:
            msg = "the CAD tools have no conversation to work in"
            raise RuntimeError(msg)
        return agent.conversation_id

    def own_part(part_id: str) -> Part | None:
        part = agent.store.part(part_id)
        return part if part and part.conversation_id == conversation() else None

    def unknown(part_id: str) -> str:
        known = [p.id for p in agent.store.parts(conversation())]
        return _failure(
            [f"there is no part {part_id!r} in this conversation"]
            + ([f"its parts are {', '.join(known)}"] if known else []),
            "get_cad_part",
        )

    def preview(part_id: str, spec: dict[str, Any], built: BuildResult | None) -> None:
        """Write the STL the part card shows; a failure only costs the preview."""
        from src.cad.files import ensure_stl  # noqa: PLC0415

        try:
            ensure_stl(part_id, spec, solid=built.solid if built else None)
        except (SpecError, ValueError, OSError):
            logger.warning(
                "Could not write the preview of part %s", part_id, exc_info=True
            )

    def conflict(part: Part, base_version: int) -> str:
        """Why an edit of an old version was refused, with what changed since."""
        changed = [
            f"v{e.version} by {e.actor}: {'; '.join(e.diff or [e.kind])}"
            for e in agent.store.events(part_id=part.id)
            if e.version is not None and e.version > base_version
        ]
        return _result(
            {
                "success": False,
                "conflict": True,
                "errors": [
                    f"'{part.name}' is now at v{part.current_version}, not v{base_version}",
                    *changed,
                ],
                "next": (
                    "Call get_cad_part to read the part as it is now, then make the "
                    f"change against v{part.current_version}. Keep what the user changed."
                ),
            }
        )

    @tool
    def create_cad_part(
        summary: str,
        spec: dict[str, Any] | None = None,
        template: str | None = None,
        template_parameters: dict[str, Any] | None = None,
    ) -> str:
        """Build a new part, from a spec or from a template with options.

        Args:
            summary: One sentence on what the part is, for its history.
            spec: The part spec, a JSON object as the system prompt describes.
            template: A template's name, instead of a spec.
            template_parameters: The template options to change from their defaults.
        """
        from src.cad.builder import build_part  # noqa: PLC0415

        started = time.perf_counter()
        attempt: dict[str, Any] = (
            {"template": template, "template_parameters": template_parameters}
            if template
            else {"spec": spec}
        )
        try:
            if bool(template) == (spec is not None):
                raise SpecError.single("arguments", "give either 'spec' or 'template'")
            data = (
                template_spec(template, template_parameters or {}) if template else spec
            )
            result = build_part(data)  # type: ignore[arg-type]
        except SpecError as e:
            errors = e.as_list()
            agent.store.log(
                conversation(),
                "build_failed",
                by(),
                changes=attempt,
                summary=summary,
                error=errors,
                elapsed_ms=_ms(started),
            )
            return _failure(errors, "create_cad_part")
        built = Built.of(result)
        part, version = agent.store.create(
            conversation(), built, by(), summary=summary, elapsed_ms=_ms(started)
        )
        preview(part.id, built.spec, result)
        return _result(
            {
                "success": True,
                "part_id": part.id,
                "name": part.name,
                "version": version.version,
                **_numbers(result.metrics),
                "parameters": _free_parameters(built.spec),
                "warnings": result.warnings,
                "next": (
                    "The part card shows the user the part, its dimensions and its "
                    "downloads. Say in a sentence or two what you made and which "
                    "values you chose; do not paste the spec or file paths."
                ),
            }
        )

    @tool
    def get_cad_part(part_id: str | None = None) -> str:
        """Read a part as it is now: its spec, version, size and recent changes.

        Call this before every edit, and pass its `version` to the edit as
        `base_version`. Without a part_id it reads the conversation's most
        recently changed part, and lists the others.

        Args:
            part_id: The part to read; leave out for the latest one.
        """
        parts = agent.store.parts(conversation())
        if not parts:
            return _failure(
                ["there is no part in this conversation yet"], "create_cad_part"
            )
        if part_id is None:
            part = max(parts, key=lambda p: p.updated_at)
        else:
            found = own_part(part_id)
            if found is None:
                return unknown(part_id)
            part = found
        version = agent.store.version(part.id)
        assert version is not None
        events = agent.store.events(part_id=part.id)
        if events:
            agent.store.mark_agent_synced(part.id, events[-1].id)
        pending = agent.store.pending_proposal(part.id)
        return _result(
            {
                "success": True,
                "part_id": part.id,
                "name": part.name,
                "version": version.version,
                "spec": version.spec,
                **_numbers(version.metrics),
                "history": [
                    f"{e.kind} by {e.actor}"
                    + (f" -> v{e.version}" if e.version else "")
                    + (f": {'; '.join(e.diff)}" if e.diff else "")
                    for e in events[-_HISTORY:]
                ],
                "pending_proposal": (
                    {"base_version": pending.base_version, "changes": pending.diff}
                    if pending
                    else None
                ),
                "other_parts": [
                    {"part_id": p.id, "name": p.name, "version": p.current_version}
                    for p in parts
                    if p.id != part.id
                ],
            }
        )

    @tool
    def edit_cad_part(
        part_id: str,
        base_version: int,
        changes: list[dict[str, Any]],
        summary: str,
    ) -> str:
        """Change a part with a list of edit operations, all or none of them.

        Args:
            part_id: The part to change.
            base_version: The version get_cad_part returned, which these changes edit.
            changes: The operations, as the system prompt describes.
            summary: One sentence on what the change does, for the part's history.
        """
        from src.cad.builder import build_part  # noqa: PLC0415

        started = time.perf_counter()
        part = own_part(part_id)
        if part is None:
            return unknown(part_id)
        if part.current_version != base_version:
            return conflict(part, base_version)
        current = agent.store.version(part.id)
        assert current is not None
        try:
            edited = apply_changes(load_spec(current.spec), changes)
            result = build_part(edited)
        except SpecError as e:
            agent.store.log(
                conversation(),
                "build_failed",
                by(),
                part_id=part.id,
                base_version=base_version,
                changes=changes,
                summary=summary,
                error=e.as_list(),
                elapsed_ms=_ms(started),
            )
            return _failure(e.as_list(), "edit_cad_part")
        built = Built.of(result)
        if built.spec_hash == current.spec_hash:
            return _failure(
                ["these changes leave the part exactly as it is"], "edit_cad_part"
            )
        try:
            version = agent.store.change(
                part.id,
                base_version,
                built,
                by(),
                changes=changes,
                summary=summary,
                elapsed_ms=_ms(started),
            )
        except VersionConflict:  # the user saved an edit while this one was building
            fresh = own_part(part.id)
            assert fresh is not None
            return conflict(fresh, base_version)
        preview(part.id, built.spec, result)
        return _result(
            {
                "success": True,
                "part_id": part.id,
                "name": built.spec["name"],
                "version": version.version,
                "changed": diff_specs(load_spec(current.spec), edited),
                **_numbers(result.metrics),
                "warnings": result.warnings,
                "next": (
                    "Done: the user sees the new version, and can undo it. Say what "
                    "changed in a sentence."
                ),
            }
        )

    @tool
    def undo_cad_part_change(part_id: str, base_version: int) -> str:
        """Undo the last change to a part, as a new version with the spec from before it.

        Args:
            part_id: The part.
            base_version: The part's current version, from get_cad_part.
        """
        part = own_part(part_id)
        if part is None:
            return unknown(part_id)
        try:
            version = agent.store.undo(part.id, base_version, by())
        except VersionConflict:
            return conflict(part, base_version)
        except NothingToUndo:
            return _failure(
                [f"'{part.name}' is at its first version; there is nothing to undo"],
                "get_cad_part",
            )
        preview(part.id, version.spec, None)
        diff = agent.store.events(part_id=part.id)[-1].diff
        return _result(
            {
                "success": True,
                "part_id": part.id,
                "version": version.version,
                "restores_version": version.restores_version,
                "changed": diff,
                **_numbers(version.metrics),
            }
        )

    @tool
    def export_cad_part(part_id: str, formats: list[str] | None = None) -> str:
        """Write a part's files: STEP for CAD, STL for printing. Both by default.

        The part card already offers the downloads; call this only when another
        step needs a file path, such as printing the part.

        Args:
            part_id: The part.
            formats: "step", "stl", or both.
        """
        from src.cad.files import ensure_step, ensure_stl  # noqa: PLC0415

        part = own_part(part_id)
        if part is None:
            return unknown(part_id)
        wanted = [f.lower().lstrip(".") for f in (formats or ["step", "stl"])]
        unsupported = sorted(set(wanted) - {"step", "stl"})
        if unsupported:
            return _failure(
                [f"cannot export {', '.join(unsupported)}; formats are step and stl"],
                "export_cad_part",
            )
        version = agent.store.version(part.id)
        assert version is not None
        started = time.perf_counter()
        try:
            files = {
                fmt: str(
                    (ensure_step if fmt == "step" else ensure_stl)(
                        part.id, version.spec
                    )
                )
                for fmt in dict.fromkeys(wanted)
            }
        except (SpecError, ValueError, OSError) as e:
            return _failure([f"the export failed: {e}"], "export_cad_part")
        agent.store.log(
            conversation(),
            "export",
            by(),
            part_id=part.id,
            version=version.version,
            changes={"formats": list(files)},
            elapsed_ms=_ms(started),
        )
        return _result(
            {
                "success": True,
                "part_id": part.id,
                "version": version.version,
                "files": files,
                "note": "The STL path can be passed on to slice and print the part.",
            }
        )

    return [
        create_cad_part,
        get_cad_part,
        edit_cad_part,
        undo_cad_part_change,
        export_cad_part,
    ]


def _ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)
