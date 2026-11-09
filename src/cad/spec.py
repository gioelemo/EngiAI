"""The part spec: named dimensions and an ordered list of features, as data.

A spec is what the CAD agent writes and what a person edits. It is validated in
three steps, and every problem found is reported at once, located and named:

1. structure (pydantic): known fields only, so a typo such as ``radious`` is an
   error, not a silently ignored key;
2. references: a feature placed on a face, or a fillet selecting edges, must
   refer to an earlier feature, and the first feature must be a body;
3. values (``resolve``): parameters are evaluated in dependency order, every
   dimension is evaluated and checked against its range, and hole patterns are
   expanded into their positions.

Units are millimetres and degrees; z is up. Faces are named on global axes
(``top``, ``bottom``, ``+x``, ``-x``, ``+y``, ``-y``) and referred to as
``"<feature>.<face>"``, or ``"part.<face>"`` for the outermost face of the
part so far.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from src.cad import expressions
from src.cad.errors import SpecError, SpecIssue
from src.cad.fasteners import FASTENERS, Fit, Size
from src.cad.materials import MaterialName

SCHEMA_VERSION = 1
NAME_PATTERN = r"[a-z][a-z0-9_]{0,31}"
FACES = ("top", "bottom", "+x", "-x", "+y", "-y")
FACE_REF_PATTERN = rf"^({NAME_PATTERN})\.(top|bottom|\+x|-x|\+y|-y)$"

MAX_PARAMETERS = 64
MAX_FEATURES = 64
MAX_INSTANCES = 400  # placed holes, cuts and extrusions in the whole part
MAX_COUNT = 100  # along one direction of a grid, or around a circle
MAX_POLYGON_POINTS = 256
MAX_LENGTH_MM = 2000.0
MAX_ANGLE_DEG = 3600.0
MIN_SIDES, MAX_SIDES = 3, 12  # a regular polygon's
MIN_CSK_ANGLE, MAX_CSK_ANGLE = 60.0, 120.0

BODY_TYPES = frozenset({"box", "cylinder", "extrude", "design"})


# --- Values ----------------------------------------------------------------------------


def _number_or_expression(value: Any) -> float | str:
    """A dimension: a number, or an expression over the parameters."""
    if isinstance(value, bool):
        msg = "must be a number or an expression, not true/false"
        raise ValueError(msg)  # noqa: TRY004 -- pydantic reports ValueError, not TypeError
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            expressions.parse(value)
        except expressions.ExpressionError as e:
            msg = f"'{value}' {e}"
            raise ValueError(msg) from None
        return value.strip()
    msg = f"must be a number or an expression, got {type(value).__name__}"
    raise ValueError(msg)


def _depth(value: Any) -> float | str:
    return "through" if value == "through" else _number_or_expression(value)


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"must be a number, got {value!r}"
        raise ValueError(msg)  # noqa: TRY004 -- pydantic reports ValueError, not TypeError
    return float(value)


Expr = Annotated[float | str, BeforeValidator(_number_or_expression)]
Depth = Annotated[float | str, BeforeValidator(_depth)]
Number = Annotated[float, BeforeValidator(_number)]
Name = Annotated[str, StringConstraints(pattern=f"^{NAME_PATTERN}$")]
FaceRef = Annotated[str, StringConstraints(pattern=FACE_REF_PATTERN)]
FaceName = Literal["top", "bottom", "+x", "-x", "+y", "-y"]
Pair = tuple[Expr, Expr]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Parameter(_Strict):
    """A named dimension: free (``value``, editable) or derived (``expr``, read-only)."""

    value: Number | None = None
    expr: str | None = None
    kind: Literal["length", "angle", "count", "ratio"] = "length"
    min: Number | None = None
    max: Number | None = None
    label: Annotated[str, StringConstraints(max_length=80)] | None = None

    @model_validator(mode="after")
    def _one_source(self) -> Parameter:
        if (self.value is None) == (self.expr is None):
            msg = "needs exactly one of 'value' (a number) or 'expr' (an expression)"
            raise ValueError(msg)
        if self.expr is not None:
            _number_or_expression(self.expr)
        if self.min is not None and self.max is not None and self.min > self.max:
            msg = f"has min {self.min:g} above max {self.max:g}"
            raise ValueError(msg)
        return self


class Align(_Strict):
    """How a body sits on a face: centred on the point, or flush with an edge."""

    u: Literal["center", "min", "max"] = "center"
    v: Literal["center", "min", "max"] = "center"


# --- Profiles (2D shapes to extrude or cut) ----------------------------------------------


class RectProfile(_Strict):
    shape: Literal["rect"]
    length: Expr
    width: Expr
    corner_radius: Expr = 0.0
    rotation: Expr = 0.0


class CircleProfile(_Strict):
    shape: Literal["circle"]
    diameter: Expr


class SlotProfile(_Strict):
    shape: Literal["slot"]
    length: Expr  # overall, end to end
    width: Expr
    rotation: Expr = 0.0


class PolygonProfile(_Strict):
    shape: Literal["polygon"]
    points: Annotated[list[Pair], Field(min_length=3, max_length=MAX_POLYGON_POINTS)]
    rotation: Expr = 0.0


class RegularPolygonProfile(_Strict):
    shape: Literal["regular_polygon"]
    sides: Expr
    across_flats: Expr
    rotation: Expr = 0.0


Profile = Annotated[
    RectProfile | CircleProfile | SlotProfile | PolygonProfile | RegularPolygonProfile,
    Field(discriminator="shape"),
]


# --- Positions (where holes, cuts and extrusions go on their face) -------------------------


class Grid(_Strict):
    count_u: Expr
    count_v: Expr = 1.0
    pitch_u: Expr = 0.0
    pitch_v: Expr = 0.0
    center: Pair = (0.0, 0.0)


class CirclePattern(_Strict):
    count: Expr
    diameter: Expr
    start_angle: Expr = 0.0
    center: Pair = (0.0, 0.0)


class Positions(_Strict):
    """Exactly one of explicit ``points``, a ``grid`` or a ``circle``, in face coordinates."""

    points: (
        Annotated[list[Pair], Field(min_length=1, max_length=MAX_INSTANCES)] | None
    ) = None
    grid: Grid | None = None
    circle: CirclePattern | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> Positions:
        given = [
            k for k in ("points", "grid", "circle") if getattr(self, k) is not None
        ]
        if len(given) != 1:
            msg = "needs exactly one of 'points', 'grid' or 'circle'"
            raise ValueError(msg)
        return self


def _origin() -> Positions:
    return Positions(points=[(0.0, 0.0)])


# --- Edge selectors (which edges a fillet or chamfer rounds) --------------------------------


class ParallelEdges(_Strict):
    """Straight edges along an axis, on the whole part or on one feature's body."""

    kind: Literal["parallel"]
    axis: Literal["x", "y", "z"]
    of: Name = "part"


class LoopEdges(_Strict):
    """The edges around a face: its outer boundary, its holes' rims, or both."""

    kind: Literal["loop"]
    face: FaceRef
    loop: Literal["outer", "inner", "all"] = "outer"


class FeatureEdges(_Strict):
    """The edges one feature made, optionally only those on one of its faces."""

    kind: Literal["feature"]
    feature: Name
    face: FaceName | None = None


class BetweenEdges(_Strict):
    """The concave edge where two bodies meet, e.g. the inside corner of an L."""

    kind: Literal["between"]
    features: tuple[Name, Name]

    @model_validator(mode="after")
    def _two(self) -> BetweenEdges:
        if self.features[0] == self.features[1]:
            msg = f"needs two different features, got '{self.features[0]}' twice"
            raise ValueError(msg)
        return self


EdgeSelector = Annotated[
    ParallelEdges | LoopEdges | FeatureEdges | BetweenEdges, Field(discriminator="kind")
]


# --- Features -----------------------------------------------------------------------------


class _Feature(_Strict):
    id: Name


class _Placed(_Feature):
    on: FaceRef | None = None
    at: Pair = (0.0, 0.0)
    align: Align = Field(default_factory=Align)


class BoxFeature(_Placed):
    type: Literal["box"]
    length: Expr  # along x (or the face's u)
    width: Expr  # along y (or v)
    height: Expr  # along z (or the face's normal)


class CylinderFeature(_Placed):
    type: Literal["cylinder"]
    diameter: Expr
    height: Expr


class ExtrudeFeature(_Feature):
    type: Literal["extrude"]
    profile: Profile
    distance: Expr
    on: FaceRef | None = None
    plane: Literal["XY", "XZ", "YZ"] | None = None
    origin: tuple[Expr, Expr, Expr] = (0.0, 0.0, 0.0)
    symmetric: bool = False
    positions: Positions = Field(default_factory=_origin)

    @model_validator(mode="after")
    def _on_or_plane(self) -> ExtrudeFeature:
        if (self.on is None) == (self.plane is None):
            msg = "needs exactly one of 'on' (a face) or 'plane' (XY, XZ or YZ)"
            raise ValueError(msg)
        return self


class DesignFeature(_Feature):
    """An optimized design as a plate: its outline extruded, centred on the origin."""

    type: Literal["design"]
    design: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{16}$")]
    length: Expr  # mm along x, the design's long side once mirrored
    thickness: Expr  # mm, along z
    threshold: Expr = 0.5  # density from which a pixel is solid
    mirror: bool = False  # a half design, such as beams2d's, made whole


class CutFeature(_Feature):
    type: Literal["cut"]
    on: FaceRef
    profile: Profile
    depth: Depth = "through"
    positions: Positions = Field(default_factory=_origin)


class HoleFeature(_Feature):
    type: Literal["hole"]
    on: FaceRef
    positions: Positions = Field(default_factory=_origin)
    size: Size | None = None
    fit: Fit = "normal"
    diameter: Expr | None = None
    depth: Depth = "through"
    style: Literal["simple", "counterbore", "countersink"] = "simple"
    cbore_diameter: Expr | None = None
    cbore_depth: Expr | None = None
    csk_diameter: Expr | None = None
    csk_angle: Expr = 90.0

    @model_validator(mode="after")
    def _consistent(self) -> HoleFeature:
        if (self.size is None) == (self.diameter is None):
            msg = "needs exactly one of 'size' (M2-M12) or 'diameter'"
            raise ValueError(msg)
        if self.fit == "tap" and self.size is None:
            msg = "fit 'tap' needs a 'size' (M2-M12)"
            raise ValueError(msg)
        if self.style != "counterbore" and (self.cbore_diameter or self.cbore_depth):
            msg = "sets counterbore dimensions but its style is not 'counterbore'"
            raise ValueError(msg)
        if self.style != "countersink" and self.csk_diameter:
            msg = "sets a countersink diameter but its style is not 'countersink'"
            raise ValueError(msg)
        if (
            self.size is None
            and self.style == "counterbore"
            and (self.cbore_diameter is None or self.cbore_depth is None)
        ):
            msg = "a counterbore without a 'size' needs 'cbore_diameter' and 'cbore_depth'"
            raise ValueError(msg)
        if (
            self.size is None
            and self.style == "countersink"
            and self.csk_diameter is None
        ):
            msg = "a countersink without a 'size' needs 'csk_diameter'"
            raise ValueError(msg)
        return self


class FilletFeature(_Feature):
    type: Literal["fillet"]
    edges: EdgeSelector
    radius: Expr


class ChamferFeature(_Feature):
    type: Literal["chamfer"]
    edges: EdgeSelector
    distance: Expr


Feature = Annotated[
    BoxFeature
    | CylinderFeature
    | ExtrudeFeature
    | DesignFeature
    | CutFeature
    | HoleFeature
    | FilletFeature
    | ChamferFeature,
    Field(discriminator="type"),
]


class PartSpec(_Strict):
    schema_version: Literal[1] = 1
    name: Annotated[str, StringConstraints(min_length=1, max_length=80)]
    units: Literal["mm"] = "mm"
    material: MaterialName = "PLA"
    description: Annotated[str, StringConstraints(max_length=500)] | None = None
    parameters: dict[str, Parameter] = Field(default_factory=dict)
    features: Annotated[list[Feature], Field(min_length=1)]


_MODELS_BY_TAG: dict[str, type[BaseModel]] = {
    "box": BoxFeature,
    "cylinder": CylinderFeature,
    "extrude": ExtrudeFeature,
    "design": DesignFeature,
    "cut": CutFeature,
    "hole": HoleFeature,
    "fillet": FilletFeature,
    "chamfer": ChamferFeature,
}
_PROFILES_BY_SHAPE: dict[str, type[BaseModel]] = {
    "rect": RectProfile,
    "circle": CircleProfile,
    "slot": SlotProfile,
    "polygon": PolygonProfile,
    "regular_polygon": RegularPolygonProfile,
}
_SELECTORS_BY_KIND: dict[str, type[BaseModel]] = {
    "parallel": ParallelEdges,
    "loop": LoopEdges,
    "feature": FeatureEdges,
    "between": BetweenEdges,
}


# --- Loading --------------------------------------------------------------------------------


def load_spec(data: dict[str, Any] | PartSpec) -> PartSpec:
    """A checked spec, or SpecError listing every problem found.

    Runs all three checks (structure, references, values), so a spec that loads
    is one the builder can be handed.
    """
    if isinstance(data, PartSpec):
        spec = data
    else:
        if not isinstance(data, dict):
            raise SpecError.single(
                "spec", f"must be an object, got {type(data).__name__}"
            )
        try:
            spec = PartSpec.model_validate(data)
        except ValidationError as e:
            raise SpecError(_structure_issues(e, data)) from None
    issues = _reference_issues(spec)
    if issues:
        raise SpecError(issues)
    resolve(spec)
    return spec


def face_ref(ref: str) -> tuple[str, str]:
    """``"base.top"`` -> ``("base", "top")``."""
    match = re.match(FACE_REF_PATTERN, ref)
    if match is None:
        msg = f"'{ref}' is not a face reference"
        raise ValueError(msg)
    return match.group(1), match.group(2)


def canonical_json(spec: PartSpec) -> str:
    """One text per spec, whatever order its fields were given in."""
    return json.dumps(
        spec.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    )


def spec_hash(spec: PartSpec) -> str:
    return hashlib.sha256(canonical_json(spec).encode()).hexdigest()


def _label(index: int, data: dict[str, Any]) -> str:
    """``features[3] (hole 'm')``, from the raw input, which may be invalid."""
    try:
        raw = data["features"][index]
        return f"features[{index}] ({raw.get('type', '?')} '{raw.get('id', '?')}')"
    except (KeyError, IndexError, TypeError, AttributeError):
        return f"features[{index}]"


_TAGS = set(_MODELS_BY_TAG) | set(_PROFILES_BY_SHAPE) | set(_SELECTORS_BY_KIND)


def _structure_issues(error: ValidationError, data: dict[str, Any]) -> list[SpecIssue]:
    issues = []
    for e in error.errors():
        loc = [
            part for part in e["loc"] if not (isinstance(part, str) and part in _TAGS)
        ]
        path = _path(loc, data)
        message = str(e["msg"]).removeprefix("Value error, ")
        hint = None
        pair = _pair_loc(loc, e["type"])
        if pair is not None:
            loc, coordinates = pair
            path = _path(loc, data)
            message = f"must be {coordinates}, a list of numbers or expressions"
            hint = "for example [0, 12.5]" if coordinates == "[u, v]" else None
        elif e["type"] == "extra_forbidden":
            known = _known_fields(loc[:-1], data)
            close = difflib.get_close_matches(str(loc[-1]), known, n=1)
            message = f"unknown field '{loc[-1]}'"
            hint = (
                f"did you mean '{close[0]}'?"
                if close
                else (f"allowed: {', '.join(known)}" if known else None)
            )
            path = _path(loc[:-1], data) or "spec"
        elif e["type"] == "missing":
            message = "is required"
        elif e["type"] == "union_tag_invalid":
            tag = (e.get("ctx") or {}).get("tag")
            expected = (e.get("ctx") or {}).get("expected_tags", "")
            message = f"'{tag}' is not one of {expected}"
        elif e["type"] == "string_pattern_mismatch":
            message = _pattern_message(loc, e.get("input"))
        issue = SpecIssue(path or "spec", message, hint)
        if issue not in issues:  # a malformed point can fail once per coordinate
            issues.append(issue)
    return issues


_PAIR_FIELDS = {
    "points": "[u, v]",
    "at": "[u, v]",
    "center": "[u, v]",
    "origin": "[x, y, z]",
}


def _pair_loc(loc: list[Any], kind: str) -> tuple[list[Any], str] | None:
    """(location of the point, its form) when a coordinate list is malformed."""
    if kind not in ("tuple_type", "too_short", "too_long", "missing"):
        return None
    for end in range(len(loc), 0, -1):
        field_name = loc[end - 1]
        if field_name in _PAIR_FIELDS:
            # A point within a list of points, else the coordinate list itself.
            stop = end + 1 if field_name == "points" and len(loc) > end else end
            if all(isinstance(part, int) for part in loc[stop:]) and all(
                isinstance(part, int) for part in loc[end:stop]
            ):
                return loc[:stop], _PAIR_FIELDS[str(field_name)]
            return None
    return None


def _path(loc: list[Any], data: dict[str, Any]) -> str:
    parts: list[str] = []
    for i, part in enumerate(loc):
        if isinstance(part, int):
            if parts and parts[-1] == "features" and i == 1:
                parts[-1] = _label(part, data)
            else:
                parts[-1] = f"{parts[-1]}[{part}]"
        else:
            parts.append(str(part))
    return ".".join(parts)


def _known_fields(loc: list[Any], data: dict[str, Any]) -> list[str]:
    """The allowed field names of the model at ``loc``, found by walking the raw input."""
    model: type[BaseModel] | None = PartSpec
    node: Any = data
    for part in loc:
        if model is None:
            return []
        node = (
            node[part] if isinstance(node, (dict, list)) and _has(node, part) else None
        )
        if part == "parameters":
            model = None
            continue
        if isinstance(part, int):
            tag = node.get("type") if isinstance(node, dict) else None
            model = _MODELS_BY_TAG.get(tag) if tag else None
            continue
        if model is None and loc and loc[0] == "parameters":
            model = Parameter
            continue
        if part == "profile":
            model = (
                _PROFILES_BY_SHAPE.get(str(node.get("shape")))
                if isinstance(node, dict)
                else None
            )
        elif part == "edges":
            model = (
                _SELECTORS_BY_KIND.get(str(node.get("kind")))
                if isinstance(node, dict)
                else None
            )
        elif part == "positions":
            model = Positions
        elif part == "grid":
            model = Grid
        elif part == "circle":
            model = CirclePattern
        elif part == "align":
            model = Align
    if loc and loc[0] == "parameters" and len(loc) == 2:  # noqa: PLR2004
        model = Parameter
    return sorted(model.model_fields) if model is not None else []


def _has(node: Any, part: Any) -> bool:
    if isinstance(node, dict):
        return part in node
    return isinstance(part, int) and 0 <= part < len(node)


def _pattern_message(loc: list[Any], value: Any) -> str:
    last = loc[-1] if loc else ""
    if last in ("on", "face"):
        return (
            f"'{value}' is not a face reference: write '<feature>.<face>' or 'part.<face>', "
            f"with the face one of {', '.join(FACES)}"
        )
    return f"'{value}' is not a valid name: lower-case letters, digits and _, starting with a letter"


# --- References -----------------------------------------------------------------------------


def _reference_issues(spec: PartSpec) -> list[SpecIssue]:
    issues: list[SpecIssue] = []
    if len(spec.parameters) > MAX_PARAMETERS:
        issues.append(
            SpecIssue(
                "parameters",
                f"has {len(spec.parameters)}; the limit is {MAX_PARAMETERS}",
            )
        )
    for name in spec.parameters:
        if not re.fullmatch(NAME_PATTERN, name):
            issues.append(
                SpecIssue(
                    f"parameters.{name}",
                    "is not a valid name: lower-case letters, digits and _, starting with a letter",
                )
            )
        elif name in expressions.RESERVED:
            issues.append(
                SpecIssue(
                    f"parameters.{name}",
                    f"'{name}' is reserved and cannot name a parameter",
                )
            )
    if len(spec.features) > MAX_FEATURES:
        issues.append(
            SpecIssue(
                "features", f"has {len(spec.features)}; the limit is {MAX_FEATURES}"
            )
        )

    seen: dict[str, str] = {}  # id -> type, of the features so far
    for index, feature in enumerate(spec.features):
        where = f"features[{index}] ({feature.type} '{feature.id}')"
        if feature.id in expressions.RESERVED:
            issues.append(
                SpecIssue(
                    where, f"'{feature.id}' is reserved and cannot name a feature"
                )
            )
        if feature.id in seen:
            issues.append(SpecIssue(where, f"repeats the id '{feature.id}'"))
        if index == 0 and feature.type not in BODY_TYPES:
            issues.append(
                SpecIssue(
                    where,
                    "the first feature must be a body (box, cylinder, extrude or design)",
                )
            )
        elif index == 0 and getattr(feature, "on", None) is not None:
            issues.append(
                SpecIssue(where, "the first body has nothing to sit on; leave out 'on'")
            )
        for ref, path in _references(feature):
            issues.extend(_check_reference(ref, path, where, seen))
        seen[feature.id] = feature.type
    return issues


def _references(feature: Any) -> list[tuple[str, str]]:
    """(feature id or 'part', field) pairs this feature refers to."""
    refs: list[tuple[str, str]] = []
    if getattr(feature, "on", None):
        refs.append((face_ref(feature.on)[0], "on"))
    edges = getattr(feature, "edges", None)
    if isinstance(edges, ParallelEdges):
        refs.append((edges.of, "edges.of"))
    elif isinstance(edges, LoopEdges):
        refs.append((face_ref(edges.face)[0], "edges.face"))
    elif isinstance(edges, FeatureEdges):
        refs.append((edges.feature, "edges.feature"))
    elif isinstance(edges, BetweenEdges):
        refs.extend((f, "edges.features") for f in edges.features)
    return refs


def _check_reference(  # noqa: PLR0911
    ref: str, path: str, where: str, seen: dict[str, str]
) -> list[SpecIssue]:
    if ref == "part" and path in ("edges.feature", "edges.features"):
        return [
            SpecIssue(
                f"{where}.{path}",
                "'part' is the whole part, not one feature; name a feature here",
            )
        ]
    if ref == "part":
        if not seen:
            return [
                SpecIssue(f"{where}.{path}", "refers to 'part' before any body exists")
            ]
        return []
    if ref not in seen:
        close = difflib.get_close_matches(ref, list(seen), n=1)
        hint = (
            f"did you mean '{close[0]}'?"
            if close
            else (f"earlier features: {', '.join(seen)}" if seen else None)
        )
        return [
            SpecIssue(
                f"{where}.{path}",
                f"refers to '{ref}', which is not an earlier feature",
                hint,
            )
        ]
    if path == "edges.of" and seen[ref] not in BODY_TYPES:
        return [
            SpecIssue(
                f"{where}.{path}",
                f"refers to '{ref}', a {seen[ref]}; 'of' takes a body or 'part'",
                f'for the edges the {seen[ref]} made, use {{"kind": "feature", "feature": "{ref}"}}',
            )
        ]
    if path in ("on", "edges.face", "edges.features") and seen[ref] not in BODY_TYPES:
        return [
            SpecIssue(
                f"{where}.{path}",
                f"refers to '{ref}', a {seen[ref]}, which has no faces of its own; use a body or 'part'",
            )
        ]
    if path == "edges.feature" and seen[ref] in ("fillet", "chamfer"):
        return [
            SpecIssue(
                f"{where}.{path}",
                f"refers to '{ref}', a {seen[ref]}, whose edges cannot be selected; "
                "select them on the body, cut or hole it rounded",
            )
        ]
    return []


# --- Values ---------------------------------------------------------------------------------

# How each numeric field is checked, by field name (a name means the same everywhere).
_FIELD_KINDS: dict[str, str] = {
    **dict.fromkeys(
        (
            "length",
            "width",
            "height",
            "diameter",
            "distance",
            "depth",
            "radius",
            "across_flats",
            "cbore_diameter",
            "cbore_depth",
            "csk_diameter",
            "thickness",
        ),
        "length",
    ),
    "threshold": "fraction",
    **dict.fromkeys(("corner_radius", "pitch_u", "pitch_v"), "nonnegative"),
    **dict.fromkeys(("rotation", "start_angle", "csk_angle"), "angle"),
    **dict.fromkeys(("count_u", "count_v", "count", "sides"), "count"),
    **dict.fromkeys(("at", "center", "origin"), "offsets"),
    "points": "points",
}


@dataclass
class ResolvedFeature:
    """A feature with every dimension a number; ``instances`` are its placements."""

    id: str
    type: str
    values: dict[str, Any]
    instances: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class Resolved:
    spec: PartSpec
    parameters: dict[str, float]
    features: list[ResolvedFeature]


def resolve(spec: PartSpec) -> Resolved:
    """Every parameter and dimension evaluated and checked; SpecError lists the problems."""
    issues: list[SpecIssue] = []
    parameters = _resolve_parameters(spec, issues)
    if issues:
        raise SpecError(issues)
    features = []
    total_instances = 0
    for index, feature in enumerate(spec.features):
        where = f"features[{index}] ({feature.type} '{feature.id}')"
        values = _resolve_values(feature.model_dump(), parameters, where, issues)
        resolved = ResolvedFeature(feature.id, feature.type, values)
        if "positions" in values:
            resolved.instances = _instances(values["positions"])
            total_instances += len(resolved.instances)
        issues.extend(_value_issues(resolved, where))
        features.append(resolved)
    if total_instances > MAX_INSTANCES:
        issues.append(
            SpecIssue(
                "features",
                f"place {total_instances} holes, cuts and extrusions; the limit is {MAX_INSTANCES}",
            )
        )
    if issues:
        raise SpecError(issues)
    return Resolved(spec, parameters, features)


def _resolve_parameters(spec: PartSpec, issues: list[SpecIssue]) -> dict[str, float]:
    depends: dict[str, set[str]] = {}
    for name, parameter in spec.parameters.items():
        if parameter.expr is None:
            depends[name] = set()
            continue
        used = expressions.names(parameter.expr)
        unknown = sorted(used - set(spec.parameters))
        for missing in unknown:
            close = difflib.get_close_matches(missing, list(spec.parameters), n=1)
            hint = f"did you mean '{close[0]}'?" if close else None
            issues.append(
                SpecIssue(
                    f"parameters.{name}",
                    f"'{parameter.expr}' uses unknown parameter '{missing}'",
                    hint,
                )
            )
        depends[name] = used & set(spec.parameters)
    if issues:
        return {}
    cycle = _find_cycle(depends)
    if cycle:
        issues.append(
            SpecIssue(
                f"parameters.{cycle[0]}", "depends on itself: " + " → ".join(cycle)
            )
        )
        return {}

    values: dict[str, float] = {}
    remaining = dict(depends)
    while remaining:
        ready = sorted(n for n, deps in remaining.items() if deps <= set(values))
        for name in ready:
            parameter = spec.parameters[name]
            try:
                value = (
                    float(parameter.value)
                    if parameter.value is not None
                    else expressions.evaluate(parameter.expr or "", values)
                )
            except expressions.ExpressionError as e:
                issues.append(
                    SpecIssue(f"parameters.{name}", f"'{parameter.expr}' {e}")
                )
                value = math.nan
            del remaining[name]
            if not math.isnan(value):
                issues.extend(_parameter_range(name, parameter, value))
            values[name] = value
    return values


def _parameter_range(name: str, parameter: Parameter, value: float) -> list[SpecIssue]:
    path = f"parameters.{name}"
    shown = (
        f"{value:g}"
        if parameter.value is not None
        else f"'{parameter.expr}' = {value:g}"
    )
    issues = []
    if parameter.min is not None and value < parameter.min - 1e-9:
        issues.append(
            SpecIssue(path, f"{shown} is below its minimum {parameter.min:g}")
        )
    if parameter.max is not None and value > parameter.max + 1e-9:
        issues.append(
            SpecIssue(path, f"{shown} is above its maximum {parameter.max:g}")
        )
    if parameter.kind == "count" and not float(value).is_integer():
        issues.append(
            SpecIssue(path, f"{shown} is a count, so it must be a whole number")
        )
    if abs(value) > MAX_LENGTH_MM and parameter.kind == "length":
        issues.append(
            SpecIssue(path, f"{shown} mm is beyond the {MAX_LENGTH_MM:g} mm limit")
        )
    return issues


def _find_cycle(depends: dict[str, set[str]]) -> list[str]:
    state: dict[str, int] = {}  # 1 visiting, 2 done
    stack: list[str] = []

    def visit(node: str) -> list[str]:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(depends.get(node, ())):
            if state.get(nxt) == 1:
                return [*stack[stack.index(nxt) :], nxt]
            if state.get(nxt) is None:
                found = visit(nxt)
                if found:
                    return found
        stack.pop()
        state[node] = 2
        return []

    for name in sorted(depends):
        if state.get(name) is None:
            found = visit(name)
            if found:
                return found
    return []


def _resolve_values(
    data: Any,
    parameters: dict[str, float],
    path: str,
    issues: list[SpecIssue],
    key: str = "",
) -> Any:
    """``data`` with every numeric field evaluated and checked, by field name."""
    if isinstance(data, dict):
        return {
            k: _resolve_values(v, parameters, f"{path}.{k}", issues, k)
            for k, v in data.items()
        }
    kind = _FIELD_KINDS.get(key)
    if kind is None or data is None or data == "through":
        return data
    if kind == "points":
        return [
            tuple(_evaluate(v, parameters, path, issues, "offset") for v in point)
            for point in data
        ]
    if kind == "offsets":
        return tuple(_evaluate(v, parameters, path, issues, "offset") for v in data)
    return _evaluate(data, parameters, path, issues, kind)


def _evaluate(
    value: Any,
    parameters: dict[str, float],
    path: str,
    issues: list[SpecIssue],
    kind: str,
) -> float:
    try:
        number = expressions.evaluate(value, parameters)
    except expressions.ExpressionError as e:
        issues.append(
            SpecIssue(path, f"'{value}' {e}" if isinstance(value, str) else str(e))
        )
        return math.nan
    shown = f"{number:g}" if not isinstance(value, str) else f"'{value}' = {number:g}"
    if kind == "length" and not 0 < number <= MAX_LENGTH_MM:
        issues.append(
            SpecIssue(path, f"{shown} mm must be above 0 and at most {MAX_LENGTH_MM:g}")
        )
    elif kind == "nonnegative" and not 0 <= number <= MAX_LENGTH_MM:
        issues.append(
            SpecIssue(path, f"{shown} mm must be between 0 and {MAX_LENGTH_MM:g}")
        )
    elif kind == "offset" and abs(number) > MAX_LENGTH_MM:
        issues.append(
            SpecIssue(path, f"{shown} mm is beyond the {MAX_LENGTH_MM:g} mm limit")
        )
    elif kind == "fraction" and not 0 < number < 1:
        issues.append(SpecIssue(path, f"{shown} must be between 0 and 1"))
    elif kind == "angle" and abs(number) > MAX_ANGLE_DEG:
        issues.append(SpecIssue(path, f"{shown} degrees is beyond ±{MAX_ANGLE_DEG:g}"))
    elif kind == "count" and (not number.is_integer() or not 1 <= number <= MAX_COUNT):
        issues.append(
            SpecIssue(path, f"{shown} must be a whole number from 1 to {MAX_COUNT}")
        )
    return number


def _instances(positions: dict[str, Any]) -> list[tuple[float, float]]:
    """Every (u, v) a pattern places; none if a count failed (already reported)."""
    counts = [
        value
        for pattern in (positions.get("grid"), positions.get("circle"))
        if pattern
        for key, value in pattern.items()
        if key.startswith("count")
    ]
    if _has_nan(positions) or any(not float(c).is_integer() or c < 1 for c in counts):
        return []
    if positions.get("points") is not None:
        return [tuple(p) for p in positions["points"]]  # type: ignore[misc]
    if positions.get("grid") is not None:
        g = positions["grid"]
        nu, nv = int(g["count_u"]), int(g["count_v"])
        cu, cv = g["center"]
        return [
            (
                cu + (i - (nu - 1) / 2) * g["pitch_u"],
                cv + (j - (nv - 1) / 2) * g["pitch_v"],
            )
            for i in range(nu)
            for j in range(nv)
        ]
    c = positions["circle"]
    count, radius = int(c["count"]), c["diameter"] / 2
    cu, cv = c["center"]
    angles = [math.radians(c["start_angle"] + 360.0 * k / count) for k in range(count)]
    return [(cu + radius * math.cos(a), cv + radius * math.sin(a)) for a in angles]


def _has_nan(data: Any) -> bool:
    if isinstance(data, float):
        return math.isnan(data)
    if isinstance(data, dict):
        return any(_has_nan(v) for v in data.values())
    if isinstance(data, (list, tuple)):
        return any(_has_nan(v) for v in data)
    return False


def _value_issues(feature: ResolvedFeature, where: str) -> list[SpecIssue]:
    """Checks that need several resolved values at once.

    Skipped for a feature with a value that already failed: comparing against
    it would only add a second, misleading message.
    """
    v = feature.values
    if _has_nan(v):
        return []
    issues = []
    profile = v.get("profile")
    if (
        profile
        and profile.get("shape") == "rect"
        and profile["corner_radius"] * 2 >= min(profile["length"], profile["width"])
    ):
        issues.append(
            SpecIssue(
                f"{where}.profile.corner_radius",
                f"{profile['corner_radius']:g} mm is too large: it must be under half of the shorter side ({min(profile['length'], profile['width']) / 2:g} mm)",
            )
        )
    if (
        profile
        and profile.get("shape") == "slot"
        and profile["length"] <= profile["width"]
    ):
        issues.append(
            SpecIssue(
                f"{where}.profile.length",
                f"a slot's overall length ({profile['length']:g} mm) must exceed its width ({profile['width']:g} mm)",
            )
        )
    if (
        profile
        and profile.get("shape") == "regular_polygon"
        and not MIN_SIDES <= profile["sides"] <= MAX_SIDES
    ):
        issues.append(
            SpecIssue(
                f"{where}.profile.sides",
                f"{profile['sides']:g} sides; a regular polygon has 3 to 12",
            )
        )
    grid = (v.get("positions") or {}).get("grid")
    if grid and grid["count_u"] > 1 and grid["pitch_u"] == 0:
        issues.append(
            SpecIssue(
                f"{where}.positions.grid.pitch_u",
                "is 0, so every hole along u would be in the same place",
            )
        )
    if grid and grid["count_v"] > 1 and grid["pitch_v"] == 0:
        issues.append(
            SpecIssue(
                f"{where}.positions.grid.pitch_v",
                "is 0, so every hole along v would be in the same place",
            )
        )
    if feature.type == "hole":
        diameter = hole_diameter(v)
        if v["style"] == "counterbore":
            cbore_d, _ = counterbore_of(v)
            if cbore_d <= diameter:
                issues.append(
                    SpecIssue(
                        f"{where}.cbore_diameter",
                        f"{cbore_d:g} mm must exceed the hole's {diameter:g} mm",
                    )
                )
        if v["style"] == "countersink":
            if countersink_of(v) <= diameter:
                issues.append(
                    SpecIssue(
                        f"{where}.csk_diameter",
                        f"{countersink_of(v):g} mm must exceed the hole's {diameter:g} mm",
                    )
                )
            if not MIN_CSK_ANGLE <= v["csk_angle"] <= MAX_CSK_ANGLE:
                issues.append(
                    SpecIssue(
                        f"{where}.csk_angle",
                        f"{v['csk_angle']:g} degrees; countersinks are 60 to 120",
                    )
                )
    return issues


def hole_diameter(values: dict[str, Any]) -> float:
    """The drilled diameter of a resolved hole."""
    from src.cad.fasteners import hole_diameter as table  # noqa: PLC0415

    return (
        values["diameter"]
        if values.get("size") is None
        else table(values["size"], values["fit"])
    )


def counterbore_of(values: dict[str, Any]) -> tuple[float, float]:
    """(diameter, depth) of a resolved counterbored hole: overrides, else the table."""
    from src.cad.fasteners import counterbore  # noqa: PLC0415

    default = (
        counterbore(values["size"]) if values.get("size") else (math.nan, math.nan)
    )
    return (
        values["cbore_diameter"]
        if values.get("cbore_diameter") is not None
        else default[0],
        values["cbore_depth"] if values.get("cbore_depth") is not None else default[1],
    )


def countersink_of(values: dict[str, Any]) -> float:
    """Surface diameter of a resolved countersink: the override, else the table."""
    from src.cad.fasteners import countersink_diameter  # noqa: PLC0415

    if values.get("csk_diameter") is not None:
        return values["csk_diameter"]
    return countersink_diameter(values["size"])


__all__ = [
    "FASTENERS",
    "PartSpec",
    "Resolved",
    "ResolvedFeature",
    "SpecError",
    "canonical_json",
    "face_ref",
    "load_spec",
    "resolve",
    "spec_hash",
]
