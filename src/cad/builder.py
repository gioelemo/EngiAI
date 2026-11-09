"""Turns a checked part spec into one valid solid, with its STL, STEP and numbers.

Features are built in order on build123d (OpenCascade underneath). After each
one the part must still be a single valid solid with some volume, and a
failure names the feature and what went wrong, in terms the agent can act on:
a body that does not touch the part, a cut that removes nothing or splits it,
a hole off the edge of its face, a fillet larger than its edges allow (with the
largest radius that does fit, found by bisection: OpenCascade fails cleanly at
the limit, in a few milliseconds per attempt).

Every tool a feature cuts with starts ``EPSILON`` outside the face it cuts
into, so no face of a tool is coplanar with a face of the part, and all of a
feature's tools are removed in one boolean.

build123d's import is heavy (IPython, sklearn), so it happens inside functions,
like OCP's. Builds hold ``_BUILD_LOCK``; a STEP write inside one then takes
``step_export._STEP_LOCK``, always in that order.

``python -m src.cad.builder --self-test`` builds every template and writes
its STL and STEP, for checking an image without pytest.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.cad.errors import SpecError
from src.cad.materials import mass_g
from src.cad.selectors import (
    FeatureShape,
    Frame,
    bounds_of,
    face_frame,
    faces_in_plane,
    not_a_face,
    on_faces,
    plane_frame,
    select_edges,
)
from src.cad.spec import (
    PartSpec,
    Resolved,
    ResolvedFeature,
    canonical_json,
    counterbore_of,
    countersink_of,
    face_ref,
    hole_diameter,
    load_spec,
    resolve,
)

if TYPE_CHECKING:
    from src.cad.designs import Clearance, Design, DesignSource

# Bump when the same spec would build different geometry: it keys cached files.
BUILDER_VERSION = 1

EPSILON = 0.01  # mm a cutting tool starts outside its face
THROUGH_MARGIN = 1.0  # mm a "through" tool reaches past the far side of the part
RIM_POINTS = 8  # around a hole's widest circle, checked to lie on its face
OUTLINE_POINTS = 16  # along a cut's outline, of which one must lie on its face
SHOWN_INSTANCES = 3  # misplaced holes listed before "and n more"
SPOT_CANDIDATES = 50  # spots tried, nearest first, for a hole that missed a design
MAX_BISECTIONS = 12
BISECTION_BUDGET_S = 1.0
SEAT_PROBE = 0.05  # mm below a counterbore or countersink that must still be material

_BUILD_LOCK = threading.Lock()


@dataclass
class BuildResult:
    """A built part: the solid, the numbers it was built from, and what it measures."""

    solid: Any
    resolved: Resolved
    metrics: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)


def cad_geometry_key(resolved: Resolved) -> str:
    """Identifies the geometry: equal for specs that resolve to the same dimensions."""
    features = [[f.id, f.type, f.values, f.instances] for f in resolved.features]
    text = json.dumps([BUILDER_VERSION, features], sort_keys=True, default=list)
    return hashlib.sha256(text.encode()).hexdigest()


def build_part(
    spec: PartSpec | dict[str, Any], designs: DesignSource | None = None
) -> BuildResult:
    """The part's solid, or SpecError naming the feature that cannot be built.

    ``designs`` provides the optimized designs a ``design`` feature refers to:
    the part store, usually.
    """
    checked = load_spec(spec)
    resolved = resolve(checked)
    started = time.perf_counter()
    with _BUILD_LOCK:
        builder = _Builder(resolved, designs)
        solid = builder.run()
        metrics = part_metrics(solid, checked.material)
    return BuildResult(
        solid,
        resolved,
        metrics,
        builder.warnings,
        {"build_s": round(time.perf_counter() - started, 4)},
    )


def part_metrics(solid: Any, material: str) -> dict[str, Any]:
    """Size, volume, area and mass, as a card or a tool result shows them."""
    from src.tools.step_export import _shape_properties  # noqa: PLC0415

    props = _shape_properties(solid.wrapped)
    low, high = np.asarray(props["bounds"])
    return {
        "size_mm": [round(float(x), 3) for x in high - low],
        "bounds_mm": [
            [round(float(x), 4) for x in low],
            [round(float(x), 4) for x in high],
        ],
        "volume_mm3": round(props["volume"], 4),
        "area_mm2": round(props["area"], 4),
        "mass_g": round(mass_g(props["volume"], material), 3),
        "material": material,
        "faces": props["faces"],
        "edges": len(solid.edges()),
    }


def write_stl(solid: Any, path: Path) -> Path:
    """A preview mesh, its chord error a thousandth of the part's size (at least 0.01 mm)."""
    from build123d import export_stl  # noqa: PLC0415

    low, high = bounds_of(solid)
    tolerance = max(0.01, 0.001 * float(np.linalg.norm(high - low)))
    with _BUILD_LOCK:  # meshing stores triangles on the shape itself
        if not export_stl(solid, str(path), tolerance=tolerance, angular_tolerance=0.2):
            msg = "the STL writer failed"
            raise ValueError(msg)
    return path


def write_step(solid: Any, path: Path, product: str) -> Path:
    """The exact B-rep as STEP, read back and compared before it is called written."""
    from src.tools.step_export import (  # noqa: PLC0415
        _read_step,
        _readback_problems,
        _shape_properties,
        _write_step,
    )

    with _BUILD_LOCK:
        written = _shape_properties(solid.wrapped)
        _write_step(solid.wrapped, path, product)
    back = _read_step(path)
    problems = _readback_problems(
        back,
        solids=1,
        volume=written["volume"],
        area=written["area"],
        bounds=written["bounds"],
        text=path.read_text(errors="replace"),
    )
    if problems:
        msg = f"the STEP file did not read back as written: {', '.join(problems)}"
        raise ValueError(msg)
    return path


# --- Building ---------------------------------------------------------------------------------


def _where(index: int, feature: ResolvedFeature) -> str:
    return f"features[{index}] ({feature.type} '{feature.id}')"


class _Builder:
    def __init__(self, resolved: Resolved, designs: DesignSource | None = None) -> None:
        self.resolved = resolved
        self.designs = designs
        self.solid: Any = None
        self.shapes: dict[str, FeatureShape] = {}
        self.warnings: list[str] = []
        # Each design body's design and values, for where a hole that missed fits.
        self.design_bodies: dict[str, tuple[Design, dict[str, Any]]] = {}

    def run(self) -> Any:
        for index, feature in enumerate(self.resolved.features):
            where = _where(index, feature)
            try:
                self._feature(feature, where)
            except SpecError:
                raise
            except _kernel_errors() as e:
                raise SpecError.single(
                    where,
                    f"could not be built ({type(e).__name__}: {e})",
                    "try other dimensions or placements",
                ) from None
        return self.solid

    def _feature(self, feature: ResolvedFeature, where: str) -> None:
        values = feature.values
        if feature.type == "box":
            self._add_body(feature, self._box(values), where)
        elif feature.type == "cylinder":
            self._add_body(feature, self._cylinder(values), where)
        elif feature.type == "extrude":
            self._add_body(feature, self._extrude(feature, where), where)
        elif feature.type == "design":
            self._add_body(feature, self._design(feature, where), where)
        elif feature.type == "cut":
            self._remove(feature, self._cut_tools(feature, where), where)
        elif feature.type == "hole":
            self._remove(feature, self._hole_tools(feature, where), where)
        else:
            self._round(feature, where)

    # --- Frames

    def frame(self, ref: str) -> Frame:
        name, face = face_ref(ref)
        source = self.solid if name == "part" else self.shapes[name].body
        return face_frame(ref, face, bounds_of(source))

    def _placement(self, values: dict[str, Any]) -> Frame:
        return (
            self.frame(values["on"])
            if values.get("on")
            else plane_frame("XY", (0, 0, 0))
        )

    # --- Bodies

    def _box(self, values: dict[str, Any]) -> Any:
        from build123d import Plane, Solid  # noqa: PLC0415

        frame = self._placement(values)
        size_u, size_v, height = values["length"], values["width"], values["height"]
        u0 = _aligned(values["align"]["u"], frame.u_range, size_u) + values["at"][0]
        v0 = _aligned(values["align"]["v"], frame.v_range, size_v) + values["at"][1]
        corners = np.array(
            [
                frame.point(u, v, n)
                for u in (u0, u0 + size_u)
                for v in (v0, v0 + size_v)
                for n in (0.0, height)
            ]
        )
        low, high = corners.min(axis=0), corners.max(axis=0)
        size_x, size_y, size_z = high - low
        return Solid.make_box(size_x, size_y, size_z, Plane(origin=tuple(low)))

    def _cylinder(self, values: dict[str, Any]) -> Any:
        from build123d import Plane, Solid  # noqa: PLC0415

        frame = self._placement(values)
        diameter = values["diameter"]
        u = _aligned(values["align"]["u"], frame.u_range, diameter) + diameter / 2
        v = _aligned(values["align"]["v"], frame.v_range, diameter) + diameter / 2
        centre = frame.point(u + values["at"][0], v + values["at"][1])
        return Solid.make_cylinder(
            diameter / 2,
            values["height"],
            Plane(origin=tuple(centre), z_dir=tuple(frame.normal)),
        )

    def _extrude(self, feature: ResolvedFeature, where: str) -> Any:
        from build123d import Solid  # noqa: PLC0415

        values = feature.values
        if values.get("on"):
            if any(values["origin"]):
                raise SpecError.single(
                    f"{where}.origin",
                    "applies only with 'plane'; on a face, place the profile with 'positions'",
                )
            frame = self.frame(values["on"])
        else:
            frame = plane_frame(values["plane"], values["origin"])
        distance = values["distance"]
        start = -distance / 2 if values["symmetric"] else 0.0
        pieces = [
            Solid.extrude(
                _profile_face(values["profile"], frame, point, start, where),
                tuple(frame.normal * distance),
            )
            for point in feature.instances
        ]
        return _fuse(pieces)

    def _design(self, feature: ResolvedFeature, where: str) -> Any:
        from src.cad.designs import design_solid  # noqa: PLC0415

        values = feature.values
        design = self.designs.design(values["design"]) if self.designs else None
        if design is None:
            raise SpecError.single(
                f"{where}.design",
                f"design '{values['design']}' is not stored",
                "import it with import_design first",
            )
        solid, warnings = design_solid(
            design,
            length=values["length"],
            thickness=values["thickness"],
            threshold=values["threshold"],
            mirror=values["mirror"],
            where=where,
        )
        self.warnings.extend(warnings)
        self.design_bodies[feature.id] = (design, values)
        return solid

    def _add_body(self, feature: ResolvedFeature, body: Any, where: str) -> None:
        self.shapes[feature.id] = FeatureShape(feature.type, body=body)
        if self.solid is None:
            solids = body.solids()
            if len(solids) != 1:
                raise SpecError.single(
                    where,
                    f"is {len(solids)} separate pieces; the first body must be one",
                )
            self._accept(solids[0], where)
            return
        before = self.solid.volume
        fused = self.solid.fuse(body).clean()
        solids = fused.solids()
        if len(solids) != 1:
            raise SpecError.single(
                where,
                "does not touch the part, so it would be a separate piece",
                "check its 'on', 'at' and 'align'",
            )
        if solids[0].volume <= before * (1 + 1e-9):
            # Not an error: a pad that a short part needs lies inside a longer one,
            # and editing the length must not make the part unbuildable.
            self.warnings.append(
                f"{where}: adds nothing at these dimensions, as it lies inside the part"
            )
            return
        self._accept(solids[0], where)

    # --- Cuts and holes

    def _through(self, frame: Frame) -> float:
        """How deep a tool must go from the frame's plane to clear the far side of the part."""
        low, high = bounds_of(self.solid)
        corners = [
            np.array((x, y, z))
            for x in (low[0], high[0])
            for y in (low[1], high[1])
            for z in (low[2], high[2])
        ]
        reach = max(float(np.dot(frame.origin - c, frame.normal)) for c in corners)
        return max(reach, 0.0) + THROUGH_MARGIN

    def _depth(self, values: dict[str, Any], frame: Frame) -> float:
        return self._through(frame) if values["depth"] == "through" else values["depth"]

    def _cut_tools(self, feature: ResolvedFeature, where: str) -> list[Any]:
        from build123d import Solid  # noqa: PLC0415

        values = feature.values
        frame = self.frame(values["on"])
        faces = self._faces(frame, values["on"], where)
        depth = self._depth(values, frame)
        tools, missed = [], []
        for index, point in enumerate(feature.instances):
            face = _profile_face(values["profile"], frame, point, 0.0, where)
            wire = face.outer_wire()
            samples = [np.array(tuple(face.center()))] + [
                np.array(tuple(wire.position_at(i / OUTLINE_POINTS)))
                for i in range(OUTLINE_POINTS)
            ]
            if not any(on_faces(faces, p) for p in samples):
                missed.append((index, point))
            tools.append(
                Solid.extrude(
                    face.moved(_shift(frame.normal * EPSILON)),
                    tuple(-frame.normal * (depth + EPSILON)),
                )
            )
        if missed:
            raise _misplaced(
                "cut",
                missed,
                len(feature.instances),
                values["on"],
                where,
                "off the face entirely",
                f"the face spans {frame.extent()}",
            )
        return tools

    def _hole_tools(self, feature: ResolvedFeature, where: str) -> list[Any]:
        from build123d import Plane, Solid  # noqa: PLC0415

        values = feature.values
        frame = self.frame(values["on"])
        faces = self._faces(frame, values["on"], where)
        radius = hole_diameter(values) / 2
        depth = self._depth(values, frame)
        seat_radius, seat, half_angle = radius, None, 0.0
        if values["style"] == "counterbore":
            cbore_diameter, cbore_depth = counterbore_of(values)
            seat_radius, seat = cbore_diameter / 2, ("counterbore", cbore_depth)
        elif values["style"] == "countersink":
            seat_radius = countersink_of(values) / 2
            half_angle = math.radians(values["csk_angle"] / 2)
            seat = ("countersink", (seat_radius - radius) / math.tan(half_angle))
        if seat and values["depth"] != "through" and seat[1] >= depth:
            raise SpecError.single(
                f"{where}.depth",
                f"{depth:g} mm is no deeper than its {seat[0]} ({seat[1]:.3g} mm)",
            )

        tools, misplaced, unsupported = [], [], []
        for index, (u, v) in enumerate(feature.instances):
            if not _fits(faces, frame, u, v, seat_radius):
                misplaced.append((index, (u, v)))
            elif seat and not self.solid.is_inside(
                tuple(
                    frame.point(
                        u + (radius + seat_radius) / 2, v, -seat[1] - SEAT_PROBE
                    )
                )
            ):
                unsupported.append((index, (u, v)))
            plane = Plane(
                origin=tuple(frame.point(u, v, EPSILON)), z_dir=tuple(-frame.normal)
            )
            tools.append(Solid.make_cylinder(radius, depth + EPSILON, plane))
            if seat and seat[0] == "counterbore":
                tools.append(Solid.make_cylinder(seat_radius, seat[1] + EPSILON, plane))
            elif seat:
                widened = seat_radius + EPSILON * math.tan(half_angle)
                tools.append(Solid.make_cone(widened, radius, seat[1] + EPSILON, plane))
        if misplaced:
            raise _misplaced(
                "hole",
                misplaced,
                len(feature.instances),
                values["on"],
                where,
                f"not fully on the face, {seat_radius * 2:.3g} mm wide: off an edge or into another opening",
                self._room_hint(values["on"], frame, faces, misplaced, seat_radius)
                or f"the face spans {frame.extent()}",
            )
        if unsupported and seat:
            raise _misplaced(
                "hole",
                unsupported,
                len(feature.instances),
                values["on"],
                where,
                f"the {seat[0]} ({seat[1]:.3g} mm deep) goes through the part, "
                "leaving the screw head nothing to sit on",
                "use a thicker part, a smaller size, or a plain hole",
            )
        self._overlap_warning(feature, seat_radius)
        return tools

    def _room_hint(
        self,
        ref: str,
        frame: Frame,
        faces: list[Any],
        misplaced: list[tuple[int, tuple[float, float]]],
        radius: float,
    ) -> str | None:
        """Where on a design body the holes that missed would fit, or None off one."""
        from src.cad.designs import clearance  # noqa: PLC0415

        name, face = face_ref(ref)
        if name not in self.design_bodies or face not in ("top", "bottom"):
            return None
        design, values = self.design_bodies[name]
        room = clearance(
            design,
            length=values["length"],
            threshold=values["threshold"],
            mirror=values["mirror"],
        )
        spots = []
        for _, (u, v) in misplaced[:SHOWN_INSTANCES]:
            spot = _nearest_spot(room, faces, frame, u, v, radius)
            if spot is None:
                return (
                    f"no spot on the design holds a {2 * radius:.3g} mm hole with a "
                    "wall as thick as its radius: use a smaller hole or a longer part"
                )
            spots.append(spot)
        scale = self._length_name(name)
        shown = ", ".join(_spot(u, v, values["length"], scale) for u, v in spots)
        return (
            f"the nearest spot{'s' if len(spots) > 1 else ''} where it fits, with a "
            f"wall as thick as its radius: {shown}"
        )

    def _length_name(self, feature_id: str) -> str | None:
        """The parameter a design body's length is, when it is one: positions scale with it."""
        feature = next(f for f in self.resolved.spec.features if f.id == feature_id)
        length = getattr(feature, "length", None)
        return length if isinstance(length, str) and length.isidentifier() else None

    def _faces(self, frame: Frame, ref: str, where: str) -> list[Any]:
        faces = faces_in_plane(self.solid, frame)
        if not faces:
            raise SpecError.single(f"{where}.on", not_a_face(ref))
        return faces

    def _overlap_warning(self, feature: ResolvedFeature, radius: float) -> None:
        points = np.array(feature.instances)
        if len(points) < 2:  # noqa: PLR2004
            return
        gaps = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
        np.fill_diagonal(gaps, np.inf)
        if gaps.min() < 2 * radius:
            first, second = np.unravel_index(np.argmin(gaps), gaps.shape)
            self.warnings.append(
                f"{feature.type} '{feature.id}': numbers {first + 1} and {second + 1} "
                f"overlap ({gaps.min():.3g} mm apart, {2 * radius:.3g} mm wide)"
            )

    def _remove(self, feature: ResolvedFeature, tools: list[Any], where: str) -> None:
        from build123d import Compound  # noqa: PLC0415

        # Kept unfused: selectors only measure distances to the tools' faces.
        self.shapes[feature.id] = FeatureShape(feature.type, cutter=Compound(tools))
        before = self.solid.volume
        result = self.solid.cut(*tools)
        solids = result.solids()
        if len(solids) > 1:
            raise SpecError.single(
                where,
                f"splits the part into {len(solids)} pieces",
                "make it shallower or smaller",
            )
        if not solids or solids[0].volume >= before * (1 - 1e-9):
            raise SpecError.single(
                where,
                "removes nothing" if solids else "removes the whole part",
                "check its face and depth" if solids else None,
            )
        self._accept(solids[0], where)

    # --- Fillets and chamfers

    def _round(self, feature: ResolvedFeature, where: str) -> None:
        values = feature.values
        edges = select_edges(
            values["edges"], self.solid, self.shapes, self.frame, where
        )
        fillet = feature.type == "fillet"
        noun = "radius" if fillet else "distance"
        size = values[noun]

        def attempt(size: float) -> Any:
            if fillet:
                return self.solid.fillet(size, edges)
            return self.solid.chamfer(size, None, edges)

        result = _try(attempt, size)
        if result is None:
            largest, failed = _largest(attempt, size)
            raise SpecError.single(
                f"{where}.{noun}",
                f"{size:g} mm does not fit these {len(edges)} edges"
                + (
                    f"; the largest {noun} that does is about {largest:g} mm"
                    if largest
                    else f", and no {noun} down to {failed:.2g} mm does either"
                ),
                None if largest else "select other edges",
            )
        self.shapes[feature.id] = FeatureShape(feature.type)
        self._accept(result, where)

    def _accept(self, solid: Any, where: str) -> None:
        from OCP.BRepCheck import BRepCheck_Analyzer  # noqa: PLC0415

        if not BRepCheck_Analyzer(solid.wrapped).IsValid() or solid.volume <= 0:
            raise SpecError.single(
                where, "left an invalid solid", "try other dimensions or placements"
            )
        self.solid = solid


def _kernel_errors() -> tuple[type[Exception], ...]:
    """What OpenCascade and build123d raise when geometry fails, and nothing else.

    A KeyError or TypeError is a bug here, and must surface as one rather than
    reach the agent as "could not be built".
    """
    from OCP.Standard import Standard_Failure  # noqa: PLC0415

    return (ValueError, RuntimeError, Standard_Failure)


def _aligned(mode: str, extent: tuple[float, float], size: float) -> float:
    """Where a body ``size`` wide starts along one axis: centred, or flush with an edge."""
    if mode == "min":
        return extent[0]
    if mode == "max":
        return extent[1] - size
    return -size / 2


def _shift(vector: np.ndarray) -> Any:
    from build123d import Location  # noqa: PLC0415

    return Location(tuple(float(x) for x in vector))


def _fuse(shapes: list[Any]) -> Any:
    if len(shapes) == 1:
        return shapes[0]
    return shapes[0].fuse(*shapes[1:]).clean()


def _try(attempt: Any, size: float) -> Any:
    """``attempt(size)`` as one valid solid, or None however it failed."""
    from OCP.BRepCheck import BRepCheck_Analyzer  # noqa: PLC0415

    try:
        result = attempt(size)
    except _kernel_errors():
        return None
    solids = result.solids()
    if len(solids) != 1 or not BRepCheck_Analyzer(solids[0].wrapped).IsValid():
        return None
    return solids[0]


def _largest(attempt: Any, size: float) -> tuple[float, float]:
    """(largest size found to work, rounded down, smallest found to fail).

    The first is 0 if nothing tried worked. Stops at ``BISECTION_BUDGET_S``: a
    failing attempt on a complex part can take a fifth of a second.
    """
    low, high = 0.0, size
    started = time.perf_counter()
    for _ in range(MAX_BISECTIONS):
        middle = (low + high) / 2
        if _try(attempt, middle) is None:
            high = middle
        else:
            low = middle
        if (
            high - low < max(0.01, size * 1e-3)
            or time.perf_counter() - started > BISECTION_BUDGET_S
        ):
            break
    return math.floor(low * 100) / 100, high


def _profile_face(
    profile: dict[str, Any],
    frame: Frame,
    point: tuple[float, float],
    offset: float,
    where: str,
) -> Any:
    """A profile as a face in the frame's plane, centred on ``point`` (u, v)."""
    from build123d import (  # noqa: PLC0415
        Circle,
        Polygon,
        Pos,
        Rectangle,
        RectangleRounded,
        RegularPolygon,
        SlotOverall,
    )

    shape = profile["shape"]
    rotation = profile.get("rotation", 0.0)
    if shape == "rect":
        sketch = (
            RectangleRounded(
                profile["length"],
                profile["width"],
                profile["corner_radius"],
                rotation=rotation,
            )
            if profile["corner_radius"] > 0
            else Rectangle(profile["length"], profile["width"], rotation=rotation)
        )
    elif shape == "circle":
        sketch = Circle(profile["diameter"] / 2)
    elif shape == "slot":
        sketch = SlotOverall(profile["length"], profile["width"], rotation=rotation)
    elif shape == "regular_polygon":
        sketch = RegularPolygon(
            profile["across_flats"] / 2,
            int(profile["sides"]),
            major_radius=False,
            rotation=rotation,
        )
    else:
        sketch = Polygon(*profile["points"], rotation=rotation, align=None)
    faces = (frame.plane(offset) * Pos(*point) * sketch).faces()
    if len(faces) != 1 or not faces[0].is_valid:
        raise SpecError.single(
            f"{where}.profile", "is not one simple outline: its edges cross or touch"
        )
    return faces[0]


def _fits(faces: list[Any], frame: Frame, u: float, v: float, radius: float) -> bool:
    """Whether a circle at (u, v) lies on the faces: its centre and RIM_POINTS around it."""
    rim = [
        (
            u + radius * math.cos(2 * math.pi * k / RIM_POINTS),
            v + radius * math.sin(2 * math.pi * k / RIM_POINTS),
        )
        for k in range(RIM_POINTS)
    ]
    return all(on_faces(faces, frame.point(*p)) for p in [(u, v), *rim])


def _nearest_spot(  # noqa: PLR0913
    room: Clearance,
    faces: list[Any],
    frame: Frame,
    u: float,
    v: float,
    radius: float,
) -> tuple[float, float] | None:
    """The nearest (u, v) to a hole that missed where it fits, with a wall around it."""
    from src.cad.designs import room_for  # noqa: PLC0415

    target = frame.point(u, v)
    for x, y in room.spots(target[0], target[1], room_for(2 * radius))[
        :SPOT_CANDIDATES
    ]:
        offset = np.array([x, y, target[2]]) - frame.origin
        spot_u, spot_v = float(offset @ frame.u), float(offset @ frame.v)
        # The design's room is per pixel; the part may hold other holes by now.
        if _fits(faces, frame, spot_u, spot_v, radius):
            return spot_u, spot_v
    return None


def _spot(u: float, v: float, length: float, scale: str | None) -> str:
    """A spot in mm, and as positions that follow the design's length when it has one."""
    text = f"({u:.1f}, {v:.1f})"
    if scale:
        text += f' = ["{u / length:.5f} * {scale}", "{v / length:.5f} * {scale}"]'
    return text


def _misplaced(  # noqa: PLR0913
    kind: str,
    instances: list[tuple[int, tuple[float, float]]],
    total: int,
    ref: str,
    where: str,
    problem: str,
    hint: str,
) -> SpecError:
    """One issue for every instance of a feature that failed the same way."""
    shown = instances[:SHOWN_INSTANCES]
    more = len(instances) - len(shown)
    numbers = ", ".join(str(index + 1) for index, _ in shown) + (
        f" and {more} more" if more else ""
    )
    at = ", ".join(f"({u:g}, {v:g})" for _, (u, v) in shown) + (", ..." if more else "")
    plural = "s" if len(instances) > 1 else ""
    return SpecError.single(
        f"{where}.positions",
        f"{kind}{plural} {numbers} of {total}, at {at} on {ref}: {problem}",
        hint,
    )


# --- Self-test ------------------------------------------------------------------------------


def _self_test() -> dict[str, Any]:
    from src.cad.templates import TEMPLATES, template_spec  # noqa: PLC0415

    report: dict[str, Any] = {"parts": {}, "ok": True}
    with tempfile.TemporaryDirectory() as tmp:
        for name in TEMPLATES:
            entry: dict[str, Any] = {}
            try:
                started = time.perf_counter()
                result = build_part(template_spec(name))
                entry["build_s"] = round(time.perf_counter() - started, 3)
                started = time.perf_counter()
                write_stl(result.solid, Path(tmp) / f"{name}.stl")
                write_step(result.solid, Path(tmp) / f"{name}.step", name)
                entry["export_s"] = round(time.perf_counter() - started, 3)
                entry |= {
                    k: result.metrics[k] for k in ("size_mm", "volume_mm3", "mass_g")
                }
            except (SpecError, ValueError) as e:
                entry["error"] = str(e)
                report["ok"] = False
            report["parts"][name] = entry
    report["spec_bytes"] = {
        name: len(canonical_json(load_spec(template_spec(name)))) for name in TEMPLATES
    }
    return report


if __name__ == "__main__":  # pragma: no cover - run inside the Docker image
    if "--self-test" in sys.argv:
        result = _self_test()
        print(json.dumps(result, indent=1))
        sys.exit(0 if result["ok"] else 1)
