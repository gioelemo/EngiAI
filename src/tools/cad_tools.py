"""The CAD agent's tools: create, read, edit, undo and export parametric parts.

``import_design`` makes an optimized 2D design available as a part's body, and
says where the design is held and loaded, so mounting holes go where they belong.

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
import math
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from langchain_core.tools import BaseTool, tool

from src.cad.errors import SpecError
from src.cad.service import (
    Outcome,
    edit_part,
    propose_edit,
    propose_undo,
    undo_part,
    write_preview,
)
from src.cad.store import Built, By, Part, PartStore
from src.cad.templates import template_spec

logger = logging.getLogger(__name__)

# How far back a part's history goes in get_cad_part.
_HISTORY = 6
# How near an anchor, as a fraction of the part's length, its room is measured.
_ANCHOR_REACH = 0.1
# Below this share of its grid's length, a design's part is said to be shorter.
_FILLS_ITS_GRID = 0.98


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

    def proposed(part: Part, outcome: Outcome) -> str:
        """A change waiting for the user, said so that it is not reported as made."""
        assert outcome.proposal is not None
        return _result(
            {
                "success": True,
                "proposed": True,
                "applied": False,
                "part_id": part.id,
                "version": part.current_version,
                "proposed_changes": outcome.diff,
                "next": (
                    "PROPOSED, not applied: the user is asked first, in the part "
                    "card, and accepts or rejects it there. Say what you proposed. "
                    "Do not say the change was made, and do not propose it again."
                ),
            }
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
            result = build_part(data, agent.store)  # type: ignore[arg-type]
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
        write_preview(part.id, built.spec, result.solid, agent.store)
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
    def import_design(
        design_path: str,
        length: float,
        threshold: float = 0.5,
        mirror: bool | None = None,
        hole_size: str | None = None,
    ) -> str:
        """Make an optimized 2D design a part's body, and say where it is held and loaded.

        Call this before adding holes, bosses or other features to a design from
        optimize_design. It returns the body to start the spec with, and the
        design's anchors (its supports and load) with the room for a hole near each.

        Args:
            design_path: The design's .npy file in outputs/, as optimize_design gave it.
            length: The design grid's length along x in mm; its height follows.
            threshold: The density above which the design is solid.
            mirror: For beams2d, mirror the half beam into the whole beam (the default).
            hole_size: A screw size (M2 to M12) to find the nearest spot for at each anchor.
        """
        return _import_design(
            agent, conversation(), design_path, length, threshold, mirror, hole_size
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
        part = own_part(part_id)
        if part is None:
            return unknown(part_id)
        change = propose_edit if agent.edit_mode == "propose" else edit_part
        outcome = change(
            agent.store, part.id, base_version, changes, by(), summary=summary
        )
        if outcome.conflict is not None:
            fresh = own_part(part.id)
            assert fresh is not None
            return conflict(fresh, base_version)
        if outcome.errors:
            return _failure(outcome.errors, "edit_cad_part")
        if outcome.unchanged:
            return _failure(
                ["these changes leave the part exactly as it is"], "edit_cad_part"
            )
        if outcome.proposal is not None:
            return proposed(part, outcome)
        assert outcome.version is not None
        return _result(
            {
                "success": True,
                "part_id": part.id,
                "name": outcome.version.spec["name"],
                "version": outcome.version.version,
                "changed": outcome.diff,
                **_numbers(outcome.metrics),
                "warnings": outcome.warnings,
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
        undo = propose_undo if agent.edit_mode == "propose" else undo_part
        outcome = undo(agent.store, part.id, base_version, by())
        if outcome.conflict is not None:
            return conflict(part, base_version)
        if outcome.nothing_to_undo:
            return _failure(
                [f"'{part.name}' is at its first version; there is nothing to undo"],
                "get_cad_part",
            )
        if outcome.proposal is not None:
            return proposed(part, outcome)
        assert outcome.version is not None
        return _result(
            {
                "success": True,
                "part_id": part.id,
                "version": outcome.version.version,
                "restores_version": outcome.version.restores_version,
                "changed": outcome.diff,
                **_numbers(outcome.metrics),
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
                        part.id, version.spec, designs=agent.store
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
        import_design,
        get_cad_part,
        edit_cad_part,
        undo_cad_part_change,
        export_cad_part,
    ]


def _import_design(  # noqa: PLR0913
    agent: CADContext,
    conversation_id: str,
    design_path: str,
    length: float,
    threshold: float,
    mirror: bool | None,
    hole_size: str | None,
) -> str:
    """import_design's work: store the design, build its body, and place its anchors."""
    from src.cad.anchors import design_anchors  # noqa: PLC0415
    from src.cad.builder import build_part  # noqa: PLC0415
    from src.cad.designs import clearance, design_layout, room_for  # noqa: PLC0415
    from src.cad.fasteners import SIZES, hole_diameter  # noqa: PLC0415
    from src.tools.design_conditions import load_conditions  # noqa: PLC0415

    path = Path(design_path)
    if path.suffix != ".npy" or not path.resolve().is_relative_to(
        Path("outputs").resolve()
    ):
        return _failure(
            [
                f"{design_path!r} is not a design in outputs/: give the .npy path "
                "optimize_design returned"
            ],
            "import_design",
        )
    if not path.is_file():
        return _failure([f"there is no design at {design_path!r}"], "import_design")
    if hole_size is not None and hole_size not in SIZES:
        return _failure(
            [f"hole_size {hole_size!r} is not one of {', '.join(SIZES)}"],
            "import_design",
        )
    record = load_conditions(path) or {}
    problem = record.get("problem_type") or path.name.split("_design")[0]
    try:
        array = np.load(path, allow_pickle=False)
        design_id = agent.store.add_design(
            conversation_id,
            array,
            problem,
            conditions=record.get("conditions"),
            source_path=str(path),
        )
    except ValueError as e:
        return _failure([str(e)], "import_design")
    mirror = problem == "beams2d" if mirror is None else mirror
    parameters: dict[str, Any] = {"length": {"value": length}}
    # A beams2d design is rounded to 0 and 1 before it is traced, so its threshold
    # only moves a wall within a pixel: it is not worth a dimension on the card.
    if problem != "beams2d":
        parameters["threshold"] = {
            "value": threshold,
            "min": 0.1,
            "max": 0.9,
            "kind": "ratio",
            "label": "Density threshold",
        }
    body = {
        "id": "design",
        "type": "design",
        "design": design_id,
        "length": "length",
        "thickness": "thickness",
        "threshold": "threshold" if "threshold" in parameters else threshold,
        "mirror": mirror,
    }
    probe = {
        "schema_version": 1,
        "name": "design",
        "parameters": {**parameters, "thickness": {"value": 1.0}},
        "features": [body],
    }
    design = agent.store.design(design_id)
    assert design is not None
    try:
        built = build_part(probe, agent.store)
        layout = design_layout(
            design, length=length, threshold=threshold, mirror=mirror
        )
        room = clearance(design, length=length, threshold=threshold, mirror=mirror)
    except SpecError as e:
        return _failure(e.as_list(), "import_design")
    anchors, notes = design_anchors(design, mirror=mirror)
    half_size = (built.metrics["size_mm"][0] / 2, built.metrics["size_mm"][1] / 2)
    # `length` is the design grid's, and a design need not fill its grid.
    spans = built.metrics["size_mm"][0] / length
    if spans < _FILLS_ITS_GRID:
        notes.append(
            f"the design's material spans {spans:.0%} of its grid along x, so the "
            f"part is {built.metrics['size_mm'][0]:g} mm long; for a part "
            f"{length:g} mm long, set length to {length / spans:.4g}"
        )
    reach = _ANCHOR_REACH * length
    places = []
    for anchor in anchors:
        x, y = layout.to_part(anchor.x, anchor.y)
        place: dict[str, Any] = {
            "name": anchor.name,
            "kind": anchor.kind,
            "at": _position(x, y, length),
            "at_mm": [round(x, 1), round(y, 1)],
            "pad_at": _position(x, y, length, half_size, layout.pixel),
            "largest_hole_mm": round(room.most_room(x, y, reach), 1),
        }
        if hole_size is not None:
            spots = room.spots(x, y, room_for(hole_diameter(hole_size, "normal")))
            spot_x, spot_y = spots[0] if len(spots) else (math.inf, math.inf)
            gap = math.dist((spot_x, spot_y), (x, y))
            place[hole_size] = (
                {
                    "at": _position(spot_x, spot_y, length),
                    "at_mm": [round(spot_x, 1), round(spot_y, 1)],
                    "from_anchor_mm": round(gap, 1),
                }
                if gap <= reach
                else None
            )
        places.append(place)
    grid_rows, grid_cols = design.array.shape
    grid_area = length * length * grid_rows / (grid_cols * (2 if mirror else 1))
    return _result(
        {
            "success": True,
            "design": design_id,
            "problem": problem,
            "size_mm": built.metrics["size_mm"][:2],
            "solid_fraction": round(built.metrics["volume_mm3"] / grid_area, 3),
            "parameters": parameters,
            "body": body,
            "face": "design.top",
            "anchors": places,
            "notes": notes + built.warnings,
            "next": (
                "Start the spec with these parameters, plus a thickness, and with "
                "`body` as its first feature; put holes and bosses on 'design.top'. "
                "Write positions as the expressions given, which follow the design "
                "when its length changes. Where an anchor's hole_size entry is not "
                "null, the hole fits there as it is: no pad."
            ),
        }
    )


def _position(
    x: float,
    y: float,
    length: float,
    half_size: tuple[float, float] | None = None,
    tolerance: float = 0.0,
) -> list[str]:
    """A point as expressions of ``length``, so it follows the design when scaled.

    With the part's ``half_size``, a coordinate on the part's edge moves in by
    ``pad/2``, so a pad of diameter ``pad`` centred there stays inside it.
    """
    position = []
    for value, half in zip((x, y), half_size or (None, None), strict=True):
        text = f"{value / length:.5f} * length"
        if half is not None and abs(abs(value) - half) <= tolerance:
            text += " + pad/2" if value < 0 else " - pad/2"
        position.append(text)
    return position


def _ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)
