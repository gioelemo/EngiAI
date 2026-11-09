"""Optimized designs as part bodies: a 2D density field becomes a solid plate.

A design enters the part store as a copy of its array (``PartStore.add_design``),
under an id that is a hash of its contents, and a spec's ``design`` feature
refers to it by that id. The builder gets designs from a ``DesignSource``
(the store) rather than from files, so a part never depends on a file in
outputs/, which Settings can clear.

The solid is the outline the STL export traces (``stl_export.outline_2d``),
extruded: the CAD part and the printed part are the same shape. Its size is
set by ``length``, the design grid's extent along x, which fixes the pixel
size; ``thickness`` is the extrusion and ``threshold`` the density above which
a pixel is solid. All three are ordinary dimensions, so the part card can edit
them. Image row 0 is at +y, as it is in the STL.

Like any first body, the solid's bounding box is centred on the origin, so the
frame of its top face and the XY plane share their coordinates: a hole on
``<body>.top`` and a pad placed ``at`` the same point line up. ``Layout`` maps
the design's pixels there, for its anchors (``src/cad/anchors.py``) and for
``clearance``, the room around each pixel that tells where a hole fits.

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


@dataclass(frozen=True)
class Layout:
    """Where a design's pixels land in the part.

    Pixel coordinates have x to the right and y up from the bottom of the
    (mirrored) field, as its outline is traced; ``centre`` is the main piece's
    bounding-box centre in them, which lands on the origin.
    """

    pixel: float  # mm
    centre: tuple[float, float]
    shape: tuple[int, int]  # rows and columns of the field

    def to_part(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.centre[0]) * self.pixel, (y - self.centre[1]) * self.pixel


def design_solid(  # noqa: PLR0913
    design: Design,
    *,
    length: float,
    thickness: float,
    threshold: float,
    mirror: bool,
    where: str,
) -> tuple[Any, list[str]]:
    """(the design as a solid plate, its bounding box centred on the origin, warnings)."""
    from build123d import Face, Solid, Wire  # noqa: PLC0415

    field, main, warnings = _outline(
        design, threshold=threshold, mirror=mirror, where=where
    )
    layout = _layout(field, main, length)

    def ring(coords: Any) -> Any:
        points = [(*layout.to_part(x, y), 0.0) for x, y in coords]
        return Wire.make_polygon(
            points[:-1], close=True
        )  # the last point repeats the first

    face = Face(
        ring(main.exterior.coords), [ring(hole.coords) for hole in main.interiors]
    )
    return Solid.extrude(face, (0.0, 0.0, thickness)), warnings


def design_layout(
    design: Design, *, length: float, threshold: float, mirror: bool
) -> Layout:
    """Where the design's pixels land in the part built from it."""
    field, main, _ = _outline(
        design, threshold=threshold, mirror=mirror, where="design"
    )
    return _layout(field, main, length)


def _layout(field: np.ndarray, main: Any, length: float) -> Layout:
    low_x, low_y, high_x, high_y = main.bounds
    rows, cols = field.shape
    return Layout(
        pixel=length / cols,
        centre=((low_x + high_x) / 2, (low_y + high_y) / 2),
        shape=(rows, cols),
    )


def _outline(
    design: Design, *, threshold: float, mirror: bool, where: str
) -> tuple[np.ndarray, Any, list[str]]:
    """(the field, the outline of its main piece in pixels with row 0 on top, warnings)."""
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
    warnings = []
    if len(pieces) > 1:
        dropped = sum(piece.area for piece in pieces[1:]) / sum(p.area for p in pieces)
        warnings.append(
            f"design '{design.id}': kept its main piece; {len(pieces) - 1} smaller "
            f"one{'s' if len(pieces) > 2 else ''} ({dropped:.1%} of the solid area) "  # noqa: PLR2004
            "do not touch it"
        )
    # Marching squares leaves a point on every pixel edge; the straight runs
    # would otherwise be a side face each, which slows every later boolean.
    return field, pieces[0].simplify(0.0), warnings


# --- Room for holes ----------------------------------------------------------------------


def room_for(diameter: float) -> float:
    """The room a hole needs: its radius, and a wall around it as thick again."""
    return diameter


@dataclass(frozen=True)
class Clearance:
    """How far each pixel centre of a design's body is from an edge or a void, in mm.

    ``xs`` and ``ys`` are the pixel centres in the part's coordinates, with
    image row 0 at +y. A pixel outside the body's main piece has no room.
    """

    xs: np.ndarray
    ys: np.ndarray
    room: np.ndarray

    def spots(self, x: float, y: float, room: float) -> np.ndarray:
        """The pixel centres with at least ``room`` mm around them, nearest (x, y) first."""
        rows, cols = np.nonzero(self.room >= room)
        points = np.column_stack([self.xs[cols], self.ys[rows]])
        distance = np.hypot(points[:, 0] - x, points[:, 1] - y)
        return points[np.argsort(distance, kind="stable")]

    def most_room(self, x: float, y: float, reach: float) -> float:
        """The most room of any pixel centre within ``reach`` mm of (x, y)."""
        grid_x, grid_y = np.meshgrid(self.xs, self.ys)
        near = np.hypot(grid_x - x, grid_y - y) <= reach
        return float(self.room[near].max()) if near.any() else 0.0


def clearance(
    design: Design, *, length: float, threshold: float, mirror: bool
) -> Clearance:
    """The room around every pixel of the design's body, for placing holes."""
    from scipy import ndimage  # noqa: PLC0415
    from shapely import contains_xy  # noqa: PLC0415

    field, main, _ = _outline(
        design, threshold=threshold, mirror=mirror, where="design"
    )
    layout = _layout(field, main, length)
    rows, cols = field.shape
    # Measured against void beyond the grid, as the outline is: the border is an edge.
    depth = np.asarray(ndimage.distance_transform_edt(np.pad(field > threshold, 1)))
    depth = depth[1:-1, 1:-1]
    # A wall lies about half a pixel from the centre of the void pixel next to it.
    room = np.clip(depth - 0.5, 0.0, None) * layout.pixel
    centres_x = np.arange(cols) + 0.5
    centres_y = rows - np.arange(rows) - 0.5  # image row 0 at the top
    grid_x, grid_y = np.meshgrid(centres_x, centres_y)
    on_body = contains_xy(main, grid_x, grid_y)  # not in a dropped speck
    return Clearance(
        xs=(centres_x - layout.centre[0]) * layout.pixel,
        ys=(centres_y - layout.centre[1]) * layout.pixel,
        room=np.where(on_body, room, 0.0),
    )
