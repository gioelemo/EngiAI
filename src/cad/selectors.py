"""Where things go and which edges a fillet means: face frames and edge selectors.

A face reference such as ``"base.top"`` names a plane with a 2D frame on it.
The frame is taken from the bounding box of that feature's own body, never from
the part as it stands, so adding features later does not move it. Its axes are
global, which keeps (u, v) predictable whatever the face:

====================  =========  =====  =====
face                  normal     u      v
====================  =========  =====  =====
``top``/``bottom``    +z / -z    x      y
``+x``/``-x``         +x / -x    y      z
``+y``/``-y``         +y / -y    x      z
====================  =========  =====  =====

The origin is the centre of that face of the box; ``"part.<face>"`` uses the
whole part's box at the time. Planes ``XY``, ``XZ`` and ``YZ`` are frames too,
right-handed (their normal is u x v), with the origin at the world origin.

Edge selectors pick from the current solid, always leaving out seam edges
(where a cylinder's surface closes on itself) and degenerate ones, which can
be neither filleted nor sensibly shown.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from src.cad.errors import SpecError

if TYPE_CHECKING:
    from collections.abc import Callable

MAX_SELECTED_EDGES = 200
TOLERANCE = 1e-6  # mm: how far a point may be from a surface and still lie on it

_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}

# face -> (axis index of the normal, sign, u axis, v axis)
_FACE_AXES: dict[str, tuple[int, int, int, int]] = {
    "top": (2, 1, 0, 1),
    "bottom": (2, -1, 0, 1),
    "+x": (0, 1, 1, 2),
    "-x": (0, -1, 1, 2),
    "+y": (1, 1, 0, 2),
    "-y": (1, -1, 0, 2),
}
_PLANES = {
    "XY": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "XZ": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "YZ": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
}


def _unit(axis: int, sign: float = 1.0) -> np.ndarray:
    vector = np.zeros(3)
    vector[axis] = sign
    return vector


@dataclass(frozen=True)
class Frame:
    """A plane with axes: ``origin + u*U + v*V``, ``normal`` pointing out of the part.

    ``u_range``/``v_range`` are the face's extent in its own coordinates, used to
    align bodies flush with an edge and to say where a misplaced hole went.
    """

    name: str
    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    normal: np.ndarray
    u_range: tuple[float, float] = (0.0, 0.0)
    v_range: tuple[float, float] = (0.0, 0.0)

    def point(self, u: float, v: float, n: float = 0.0) -> np.ndarray:
        return self.origin + u * self.u + v * self.v + n * self.normal

    def plane(self, offset: float = 0.0) -> Any:
        """A build123d plane whose local x and y are this frame's u and v."""
        from build123d import Plane  # noqa: PLC0415

        return Plane(
            origin=tuple(self.origin + offset * self.normal),
            x_dir=tuple(self.u),
            z_dir=tuple(np.cross(self.u, self.v)),
        )

    def extent(self) -> str:
        (u0, u1), (v0, v1) = self.u_range, self.v_range
        return f"u {u0:g} to {u1:g}, v {v0:g} to {v1:g}"


def face_frame(name: str, face: str, bounds: np.ndarray) -> Frame:
    """The frame on one face of a bounding box ``[[xmin, ymin, zmin], [xmax, ...]]``."""
    axis, sign, u_axis, v_axis = _FACE_AXES[face]
    low, high = bounds
    origin = (low + high) / 2
    origin[axis] = high[axis] if sign > 0 else low[axis]
    half_u = (high[u_axis] - low[u_axis]) / 2
    half_v = (high[v_axis] - low[v_axis]) / 2
    return Frame(
        name,
        origin,
        _unit(u_axis),
        _unit(v_axis),
        _unit(axis, sign),
        (-half_u, half_u),
        (-half_v, half_v),
    )


def plane_frame(plane: str, origin: tuple[float, float, float]) -> Frame:
    u, v = (np.array(axis) for axis in _PLANES[plane])
    return Frame(plane, np.array(origin, dtype=float), u, v, np.cross(u, v))


def bounds_of(shape: Any) -> np.ndarray:
    box = shape.bounding_box()
    return np.array(
        [[box.min.X, box.min.Y, box.min.Z], [box.max.X, box.max.Y, box.max.Z]]
    )


# --- Faces of the part in a frame's plane -------------------------------------------------


def faces_in_plane(solid: Any, frame: Frame) -> list[Any]:
    """The part's planar faces lying in the frame's plane and facing its way."""
    from build123d import GeomType  # noqa: PLC0415

    found = []
    for face in solid.faces():
        if face.geom_type != GeomType.PLANE:
            continue
        normal = np.array(tuple(face.normal_at()))
        if np.dot(normal, frame.normal) < 1 - 1e-9:
            continue
        if abs(np.dot(np.array(tuple(face.center())) - frame.origin, frame.normal)) > (
            TOLERANCE * 10
        ):
            continue
        found.append(face)
    return found


def not_a_face(ref: str) -> str:
    return (
        f"{ref} is not a flat face of the part: that side is curved, "
        "or something covers or cut it away"
    )


def on_faces(faces: list[Any], point: np.ndarray) -> bool:
    """Whether a point in the plane lies on one of these faces, its boundary included."""
    from OCP.BRepClass import BRepClass_FaceClassifier  # noqa: PLC0415
    from OCP.gp import gp_Pnt  # noqa: PLC0415
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON  # noqa: PLC0415

    classifier = BRepClass_FaceClassifier()
    for face in faces:
        classifier.Perform(face.wrapped, gp_Pnt(*map(float, point)), TOLERANCE)
        if classifier.State() in (TopAbs_IN, TopAbs_ON):
            return True
    return False


# --- Edges ----------------------------------------------------------------------------------


@dataclass
class EdgeInfo:
    """An edge of the part with what the selectors ask about it."""

    edge: Any
    midpoint: np.ndarray
    low: np.ndarray
    high: np.ndarray
    direction: np.ndarray | None  # a straight edge's, else None
    concave: bool


def part_edges(solid: Any) -> list[EdgeInfo]:
    """Every edge two distinct faces share: seams and degenerate edges left out."""
    from build123d import Edge, GeomType  # noqa: PLC0415
    from OCP.BRep import BRep_Tool  # noqa: PLC0415
    from OCP.ChFi3d import ChFi3d  # noqa: PLC0415
    from OCP.ChFiDS import ChFiDS_Concave  # noqa: PLC0415
    from OCP.collections import (  # noqa: PLC0415
        IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EdgeFaces,
    )
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE  # noqa: PLC0415
    from OCP.TopExp import TopExp  # noqa: PLC0415
    from OCP.TopoDS import TopoDS  # noqa: PLC0415

    edge_faces = EdgeFaces()
    TopExp.MapShapesAndAncestors_s(solid.wrapped, TopAbs_EDGE, TopAbs_FACE, edge_faces)
    found = []
    for index in range(1, edge_faces.Size() + 1):
        native = TopoDS.Edge(edge_faces.FindKey(index))
        # Read with First/Last: iterating the OCP list takes ~6 ms an edge.
        faces = edge_faces.FindFromIndex(index)
        first, last = faces.First(), faces.Last()
        if (
            BRep_Tool.Degenerated_s(native)
            or faces.Size() != 2  # noqa: PLR2004 -- a seam lists its one face twice
            or first.IsSame(last)
        ):
            continue
        edge = Edge(native)
        box = edge.bounding_box()
        direction = None
        if edge.geom_type == GeomType.LINE:
            direction = np.array(tuple(edge.tangent_at(0.5)))
        concave = (
            ChFi3d.DefineConnectType_s(
                native, TopoDS.Face(first), TopoDS.Face(last), 1e-6, True
            )
            == ChFiDS_Concave
        )
        found.append(
            EdgeInfo(
                edge,
                np.array(tuple(edge.position_at(0.5))),
                np.array([box.min.X, box.min.Y, box.min.Z]),
                np.array([box.max.X, box.max.Y, box.max.Z]),
                direction,
                concave,
            )
        )
    return found


def _near(shape: Any, tolerance: float) -> Callable[[np.ndarray], bool]:
    """A test for whether a point lies within ``tolerance`` of a shape's boundary."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex  # noqa: PLC0415
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape  # noqa: PLC0415
    from OCP.gp import gp_Pnt  # noqa: PLC0415

    def near(point: np.ndarray) -> bool:
        vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, point))).Vertex()
        distance = BRepExtrema_DistShapeShape(vertex, shape.wrapped)
        return distance.IsDone() and distance.Value() <= tolerance

    return near


def boundary(shape: Any) -> Any:
    """A solid's faces as one shape, so distances measure to its surface, not its inside."""
    from build123d import Compound  # noqa: PLC0415

    return Compound(shape.faces())


def outline(shape: Any) -> Any:
    from build123d import Compound  # noqa: PLC0415

    return Compound(shape.edges())


@dataclass
class FeatureShape:
    """What a feature added or removed, kept so later selectors can refer to it.

    ``body`` is a body feature's own solid; ``cutter`` the tools a cut or hole
    removed. Frames are taken from ``body``'s bounding box.
    """

    type: str
    body: Any = None
    cutter: Any = None


def select_edges(  # noqa: PLR0912
    selector: dict[str, Any],
    solid: Any,
    shapes: dict[str, FeatureShape],
    frame_of: Callable[[str], Frame],
    where: str,
) -> list[Any]:
    """The edges a resolved selector picks, or SpecError saying why there are none."""
    edges = part_edges(solid)
    tolerance = TOLERANCE * max(1.0, float(np.ptp(bounds_of(solid), axis=0).max()))
    kind = selector["kind"]
    path = f"{where}.edges"
    if kind == "parallel":
        axis = np.array(_AXES[selector["axis"]])
        chosen = [
            e
            for e in edges
            if e.direction is not None and abs(np.dot(e.direction, axis)) > 1 - 1e-9
        ]
        of = selector["of"]
        if of != "part":
            near = _near(boundary(shapes[of].body), tolerance)
            chosen = [e for e in chosen if near(e.midpoint)]
        what = f"there are no straight edges along {selector['axis']}" + (
            f" on '{of}'" if of != "part" else ""
        )
    elif kind == "loop":
        frame = frame_of(selector["face"])
        faces = faces_in_plane(solid, frame)
        if not faces:
            raise SpecError.single(path, not_a_face(selector["face"]))
        wanted: set[Any] = (
            set()
        )  # build123d shapes hash and compare as OpenCascade's IsSame
        for face in faces:
            wires = []
            if selector["loop"] in ("outer", "all"):
                wires.append(face.outer_wire())
            if selector["loop"] in ("inner", "all"):
                wires.extend(face.inner_wires())
            for wire in wires:
                wanted.update(wire.edges())
        chosen = [e for e in edges if e.edge in wanted]
        what = f"there are no {selector['loop']} edges around {selector['face']}" + (
            " (it has no holes)" if selector["loop"] == "inner" else ""
        )
    elif kind == "feature":
        shape = shapes[selector["feature"]]
        if shape.body is not None:
            near = _near(outline(shape.body), tolerance)
        else:
            near = _near(boundary(shape.cutter), tolerance)
        chosen = [e for e in edges if near(e.midpoint)]
        if selector.get("face") and chosen:
            chosen = _extreme(chosen, selector["face"], tolerance)
        what = f"there are no edges of '{selector['feature']}'" + (
            f" on its {selector['face']} side" if selector.get("face") else ""
        )
    else:
        first, second = selector["features"]
        near_first = _near(boundary(shapes[first].body), tolerance)
        near_second = _near(boundary(shapes[second].body), tolerance)
        chosen = [
            e
            for e in edges
            if e.concave and near_first(e.midpoint) and near_second(e.midpoint)
        ]
        what = f"there is no inside corner where '{first}' and '{second}' meet"
    if not chosen:
        raise SpecError.single(path, f"selects no edges: {what}")
    if len(chosen) > MAX_SELECTED_EDGES:
        raise SpecError.single(
            path,
            f"selects {len(chosen)} edges; the limit is {MAX_SELECTED_EDGES}, so pick fewer",
        )
    return [e.edge for e in chosen]


def _extreme(edges: list[EdgeInfo], face: str, tolerance: float) -> list[EdgeInfo]:
    """The edges lying flat at the far end of the selection in a face's direction."""
    axis, sign, _, _ = _FACE_AXES[face]
    if sign > 0:
        level = max(e.high[axis] for e in edges)
        return [
            e
            for e in edges
            if e.high[axis] > level - tolerance and e.low[axis] > level - tolerance
        ]
    level = min(e.low[axis] for e in edges)
    return [
        e
        for e in edges
        if e.low[axis] < level + tolerance and e.high[axis] < level + tolerance
    ]
