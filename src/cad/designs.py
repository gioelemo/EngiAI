"""Optimized designs as part bodies: a 2D density field becomes a solid plate.

A design enters the part store as a copy of its array (``PartStore.add_design``),
under an id that is a hash of its contents, and a spec's ``design`` feature
refers to it by that id. The builder gets designs from a ``DesignSource``
(the store) rather than from files, so a part never depends on a file in
outputs/, which Settings can clear.

The solid is the outline the STL export traces (``stl_export.outline_2d``),
extruded: the CAD part and the printed part are the same shape. Its size is
set by ``length``, the part's extent along x, which fixes the pixel size;
``thickness`` is the extrusion and ``threshold`` the density above which a
pixel is solid. All three are ordinary dimensions, so the part card can edit
them. Image row 0 is at +y, as it is in the STL.

A design that thresholds into several pieces keeps its largest, which carries
nearly all of a topology-optimized design's material; the rest are specks,
and a warning says how much was dropped.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from src.cad.errors import SpecError

# Problems whose designs are 2D material layouts a part can be made of.
# photonics2d's is a permittivity map: extruding it makes no part.
STRUCTURAL_2D = ("beams2d", "thermoelastic2d")
MAX_DESIGN_CELLS = 1_000_000


@dataclass(frozen=True)
class Design:
    id: str
    problem: str
    array: np.ndarray
    conditions: dict[str, Any] | None = None
    source_path: str | None = None


class DesignSource(Protocol):
    def design(self, design_id: str) -> Design | None: ...


def design_id(array: np.ndarray) -> str:
    """The id a design is stored and referred to by: a hash of what it is."""
    digest = hashlib.sha256()
    digest.update(f"{array.dtype.str}{array.shape}".encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()[:16]


def encode(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def decode(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data), allow_pickle=False)


def check_design(array: Any, problem: str) -> np.ndarray:
    """The array as a design that can be made into a part, or ValueError saying why not."""
    if problem not in STRUCTURAL_2D:
        known = ", ".join(STRUCTURAL_2D)
        msg = f"{problem} designs cannot be made into parts; these can: {known}"
        raise ValueError(msg)
    array = np.asarray(array)
    if array.ndim != 2:  # noqa: PLR2004
        msg = (
            f"only 2D designs can be made into parts so far; this one is {array.ndim}D"
        )
        raise ValueError(msg)
    if not np.issubdtype(array.dtype, np.number) or array.size > MAX_DESIGN_CELLS:
        msg = f"not a design: a {array.dtype} array of shape {array.shape}"
        raise ValueError(msg)
    return np.nan_to_num(array.astype(np.float32))


def design_solid(  # noqa: PLR0913
    design: Design,
    *,
    length: float,
    thickness: float,
    threshold: float,
    mirror: bool,
    where: str,
) -> tuple[Any, list[str]]:
    """(the design as a solid plate centred on the origin, warnings)."""
    from build123d import Face, Solid, Wire  # noqa: PLC0415

    from src.tools.stl_export import _prepare_field, outline_2d  # noqa: PLC0415

    field = _prepare_field(design.array, design.problem, mirror_y=mirror)
    try:
        outline = outline_2d(field.astype(np.float32), level=threshold)
        pieces = sorted(outline.geoms, key=lambda piece: piece.area, reverse=True)
    except ValueError:
        pieces = []
    if not pieces:
        raise SpecError.single(
            f"{where}.threshold",
            f"nothing in the design is solid at {threshold:g}",
            "lower the threshold",
        )
    pixel = length / field.shape[1]
    half_x, half_y = field.shape[1] * pixel / 2, field.shape[0] * pixel / 2

    def ring(coords: Any) -> Any:
        points = [(x * pixel - half_x, y * pixel - half_y, 0.0) for x, y in coords]
        return Wire.make_polygon(
            points[:-1], close=True
        )  # the last point repeats the first

    # Marching squares leaves a point on every pixel edge; the straight runs
    # would otherwise be a side face each, which slows every later boolean.
    main = pieces[0].simplify(0.0)
    face = Face(
        ring(main.exterior.coords), [ring(hole.coords) for hole in main.interiors]
    )
    warnings = []
    if len(pieces) > 1:
        dropped = sum(piece.area for piece in pieces[1:]) / sum(p.area for p in pieces)
        warnings.append(
            f"design '{design.id}': kept its main piece; {len(pieces) - 1} smaller "
            f"one{'s' if len(pieces) > 2 else ''} ({dropped:.1%} of the solid area) "  # noqa: PLR2004
            "do not touch it"
        )
    return Solid.extrude(face, (0.0, 0.0, thickness)), warnings
