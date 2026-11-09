"""Where an optimized design is held and loaded: where its mounting holes belong.

beams2d's supports never change: EngiBench's half beam rests on a roller at
its bottom-right corner, and its left edge is the symmetry line, so the
mirrored whole beam rests on both bottom corners. The load is at
``forcedist`` along the top, placed as the stiffness check places it
(``beams2d_load_case``).

thermoelastic2d's supports, loads and heat sinks are 65x65 node masks, and
each connected group of their nodes is an anchor at the group's centre.
EngiBench numbers nodes top88-style, so ``mask[r, c]`` is the node at x = r
and y = c down from the top: the transpose of the design's image, which its
own plots undo the same way.

Both read the conditions saved with the design (``design_conditions``);
without them a load, or every thermoelastic anchor, is unknown, never assumed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from src.cad.designs import Design

# thermoelastic2d's anchors: (name, kind, the masks whose nodes they are).
_THERMOELASTIC = (
    ("support", "support", ("fixed_elements",)),
    ("load", "load", ("force_elements_x", "force_elements_y")),
    ("heat sink", "heat sink", ("heatsink_elements",)),
)


@dataclass(frozen=True)
class Anchor:
    """A support or load, in pixels of the (mirrored) field: x right, y up from its bottom.

    ``designs.Layout.to_part`` puts it in the part's coordinates.
    """

    name: str
    kind: str  # "support", "load" or "heat sink"
    x: float
    y: float


def design_anchors(design: Design, *, mirror: bool) -> tuple[list[Anchor], list[str]]:
    """(the design's supports and loads, notes on what is not known)."""
    if design.problem == "thermoelastic2d":
        return _thermoelastic(design, mirror=mirror)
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


def _thermoelastic(design: Design, *, mirror: bool) -> tuple[list[Anchor], list[str]]:
    from scipy import ndimage  # noqa: PLC0415

    from src.tools.design_conditions import mask  # noqa: PLC0415

    conditions = design.conditions or {}
    masks = {
        key: mask(conditions.get(key)) for _, _, keys in _THERMOELASTIC for key in keys
    }
    if any(value is None for value in masks.values()):
        return [], [
            "where this thermoelastic2d design is held and loaded is not known: no "
            "conditions were saved with it"
        ]
    rows, cols = design.array.shape
    found = []
    for name, kind, keys in _THERMOELASTIC:
        nodes = np.zeros_like(masks[keys[0]], dtype=bool)
        for key in keys:
            nodes |= masks[key] == 1
        groups, count = ndimage.label(nodes, structure=np.ones((3, 3)))
        for index in range(1, count + 1):
            node_x, node_down = np.argwhere(groups == index).mean(axis=0)
            label = name if count == 1 else f"{name} {index}"
            found.append(Anchor(label, kind, float(node_x), float(rows - node_down)))
    if mirror:  # the design is the left half, its mirror image the right
        found += [
            Anchor(f"mirrored {a.name}", a.kind, 2.0 * cols - a.x, a.y) for a in found
        ]
    return found, []
