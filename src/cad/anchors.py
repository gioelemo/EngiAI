"""Where an optimized design is held and loaded: where its mounting holes belong.

Only beams2d's are known so far. Its supports never change: EngiBench's half
beam rests on a roller at its bottom-right corner, and its left edge is the
symmetry line, so the mirrored whole beam rests on both bottom corners. The
load is at ``forcedist`` along the top, placed as the stiffness check places it
(``beams2d_load_case``), and read from the conditions saved with the design;
without them it is unknown, never assumed.

thermoelastic2d's supports are node masks that nothing saves with a design
yet, so it has no anchors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.cad.designs import Design


@dataclass(frozen=True)
class Anchor:
    """A support or load, in pixels of the (mirrored) field: x right, y up from its bottom.

    ``designs.Layout.to_part`` puts it in the part's coordinates.
    """

    name: str
    kind: str  # "support" or "load"
    x: float
    y: float


def design_anchors(design: Design, *, mirror: bool) -> tuple[list[Anchor], list[str]]:
    """(the design's supports and load, notes on what is not known)."""
    if design.problem != "beams2d":
        return [], [
            f"where a {design.problem} design is held and loaded is not known, "
            "so it has no anchors"
        ]
    from src.tools.structural_check import beams2d_load_case  # noqa: PLC0415

    nely, nelx = design.array.shape
    notes = []
    if mirror:
        found = [
            Anchor("left support", "support", 0.0, 0.0),
            Anchor("right support", "support", 2.0 * nelx, 0.0),
        ]
        # The half beam is the right half, so its symmetry edge is the middle.
        start = float(nelx)
    else:
        found = [Anchor("support", "support", float(nelx), 0.0)]
        start = 0.0
        notes.append(
            "this is half of a symmetric beam: its left edge is the symmetry line, "
            "where the mirrored half would join; mirror it for the whole beam"
        )
    forcedist = (design.conditions or {}).get("forcedist")
    try:
        case = None if forcedist is None else beams2d_load_case(nelx, nely, forcedist)
    except ValueError:
        case = None
    if case is None:
        notes.append(
            "the load position is unknown: no conditions were saved with this design"
        )
        return found, notes
    # The load node, counted from the half beam's symmetry edge and its bottom.
    node_x, node_y = case.node
    if mirror and node_x > 0:
        found += [
            Anchor("load", "load", start + node_x, float(node_y)),
            Anchor("mirrored load", "load", start - node_x, float(node_y)),
        ]
    else:
        found.append(Anchor("load", "load", start + node_x, float(node_y)))
    return found, notes
