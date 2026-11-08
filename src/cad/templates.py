"""Common parts as ready-made specs, the surest way to a valid part on the first try.

A template is not a special kind of part: it writes an ordinary spec whose
dimensions are named parameters, with ranges, so the result can be edited like
anything the agent writes by hand. Options that change a part's structure (a
counterbore or not, which screw size) are chosen when the template is filled
in; everything numeric stays a parameter, hole counts included.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from src.cad.errors import SpecError, SpecIssue
from src.cad.fasteners import SIZES


@dataclass(frozen=True)
class Option:
    """One thing a template asks for, with its default and range."""

    default: float | int | str | bool
    label: str
    min: float | None = None
    max: float | None = None
    kind: str = "length"  # length | count | size | flag


@dataclass(frozen=True)
class Template:
    description: str
    options: dict[str, Option]
    build: Callable[[dict[str, Any]], dict[str, Any]]


def _param(
    options: dict[str, Option], values: dict[str, Any], name: str
) -> dict[str, Any]:
    option = options[name]
    parameter: dict[str, Any] = {"value": values[name], "label": option.label}
    if option.kind == "count":
        parameter["kind"] = "count"
    if option.min is not None:
        parameter["min"] = option.min
    if option.max is not None:
        parameter["max"] = option.max
    return parameter


def _parameters(
    options: dict[str, Option], values: dict[str, Any], names: list[str]
) -> dict[str, Any]:
    return {name: _param(options, values, name) for name in names}


def _hole(
    feature_id: str,
    on: str,
    values: dict[str, Any],
    positions: dict[str, Any],
    **extra: Any,
) -> dict[str, Any]:
    return {
        "id": feature_id,
        "type": "hole",
        "on": on,
        "size": values["hole_size"],
        "positions": positions,
        **extra,
    }


# --- Plates ---------------------------------------------------------------------------------

_PLATE = {
    "length": Option(100, "Length", 5, 1000),
    "width": Option(60, "Width", 5, 1000),
    "thickness": Option(5, "Thickness", 0.5, 100),
    "corner_radius": Option(0, "Corner radius", 0, 200),
    "hole_size": Option("none", "Hole size (M2-M12, or none)", kind="size"),
    "holes_u": Option(2, "Holes along the length", 1, 20, "count"),
    "holes_v": Option(2, "Holes along the width", 1, 20, "count"),
    "inset": Option(10, "Hole distance from the edge", 1, 500),
    "counterbore": Option(False, "Counterbored holes", kind="flag"),
}


def _plate(values: dict[str, Any], name: str = "Plate") -> dict[str, Any]:
    with_holes = values["hole_size"] != "none"
    numeric = ["length", "width", "thickness"]
    features: list[dict[str, Any]] = [
        {
            "id": "plate",
            "type": "box",
            "length": "length",
            "width": "width",
            "height": "thickness",
        }
    ]
    if values["corner_radius"] > 0:
        numeric.append("corner_radius")
        features.append(
            {
                "id": "corners",
                "type": "fillet",
                "edges": {"kind": "parallel", "axis": "z", "of": "plate"},
                "radius": "corner_radius",
            }
        )
    if with_holes:
        numeric += ["holes_u", "holes_v", "inset"]
        features.append(
            _hole(
                "holes",
                "plate.top",
                values,
                {
                    "grid": {
                        "count_u": "holes_u",
                        "count_v": "holes_v",
                        "pitch_u": "length - 2*inset",
                        "pitch_v": "width - 2*inset",
                    }
                },
                **({"style": "counterbore"} if values["counterbore"] else {}),
            )
        )
    return {
        "schema_version": 1,
        "name": name,
        "parameters": _parameters(_PLATE, values, numeric),
        "features": features,
    }


_MOUNTING_PLATE = {
    **_PLATE,
    "length": Option(120, "Length", 5, 1000),
    "width": Option(80, "Width", 5, 1000),
    # An M6 counterbore is 6.4 mm deep: thinner, and its seat goes straight through.
    "thickness": Option(10, "Thickness", 0.5, 100),
    "corner_radius": Option(5, "Corner radius", 0, 200),
    "hole_size": Option("M6", "Hole size (M2-M12)", kind="size"),
    "inset": Option(15, "Hole distance from the edge", 1, 500),
    "counterbore": Option(True, "Counterbored holes", kind="flag"),
}


# --- Brackets -------------------------------------------------------------------------------

_L_BRACKET = {
    "width": Option(80, "Width", 10, 1000),
    "depth": Option(50, "Base depth", 5, 1000),
    "height": Option(40, "Upright height", 5, 1000),
    "thickness": Option(3, "Thickness", 0.5, 50),
    "hole_size": Option("M6", "Hole size (M2-M12)", kind="size"),
    "holes": Option(2, "Holes per leg", 1, 10, "count"),
    "inset": Option(15, "Hole distance from the side", 1, 500),
    "fillet": Option(3, "Inside corner radius (0 for none)", 0, 50),
}


def _l_bracket(values: dict[str, Any]) -> dict[str, Any]:
    numeric = ["width", "depth", "height", "thickness", "holes", "inset"]
    row = {"grid": {"count_u": "holes", "pitch_u": "width - 2*inset"}}
    features: list[dict[str, Any]] = [
        {
            "id": "base",
            "type": "box",
            "length": "width",
            "width": "depth",
            "height": "thickness",
        },
        # Flush with the base's back edge (its +y side), standing up.
        {
            "id": "upright",
            "type": "box",
            "on": "base.top",
            "align": {"v": "max"},
            "length": "width",
            "width": "thickness",
            "height": "height",
        },
        # Centred in the base the upright leaves free, and at the upright's mid-height.
        _hole(
            "base_holes",
            "base.top",
            values,
            {"grid": {**row["grid"], "center": [0, "-thickness/2"]}},
        ),
        _hole("upright_holes", "upright.-y", values, row),
    ]
    if values["fillet"] > 0:
        numeric.append("fillet")
        features.append(
            {
                "id": "inside_corner",
                "type": "fillet",
                "edges": {"kind": "between", "features": ["base", "upright"]},
                "radius": "fillet",
            }
        )
    return {
        "schema_version": 1,
        "name": "L-bracket",
        "parameters": _parameters(_L_BRACKET, values, numeric),
        "features": features,
    }


_T_BRACKET = {
    "width": Option(100, "Width", 10, 1000),
    "depth": Option(40, "Base depth", 5, 1000),
    "height": Option(60, "Stem height", 5, 1000),
    "thickness": Option(5, "Thickness", 0.5, 50),
    "hole_size": Option("M6", "Hole size (M2-M12)", kind="size"),
    "holes": Option(2, "Holes per side", 1, 10, "count"),
    "inset": Option(15, "Hole distance from the end", 1, 500),
    "fillet": Option(3, "Inside corner radius (0 for none)", 0, 50),
}


def _t_bracket(values: dict[str, Any]) -> dict[str, Any]:
    numeric = ["width", "depth", "height", "thickness", "holes", "inset"]
    features: list[dict[str, Any]] = [
        {
            "id": "base",
            "type": "box",
            "length": "width",
            "width": "depth",
            "height": "thickness",
        },
        {
            "id": "stem",
            "type": "box",
            "on": "base.top",
            "length": "width",
            "width": "thickness",
            "height": "height",
        },
        # Two rows of holes, one either side of the stem, centred in the base that is left.
        _hole(
            "holes",
            "base.top",
            values,
            {
                "grid": {
                    "count_u": "holes",
                    "count_v": 2,
                    "pitch_u": "width - 2*inset",
                    "pitch_v": "(depth + thickness)/2",
                }
            },
        ),
    ]
    if values["fillet"] > 0:
        numeric.append("fillet")
        features.append(
            {
                "id": "inside_corners",
                "type": "fillet",
                "edges": {"kind": "between", "features": ["base", "stem"]},
                "radius": "fillet",
            }
        )
    return {
        "schema_version": 1,
        "name": "T-bracket",
        "parameters": _parameters(_T_BRACKET, values, numeric),
        "features": features,
    }


# --- Round parts ------------------------------------------------------------------------------

_FLANGE = {
    "outer_diameter": Option(80, "Outer diameter", 10, 1000),
    "bore": Option(30, "Bore diameter", 1, 900),
    "thickness": Option(10, "Thickness", 1, 200),
    "bolts": Option(6, "Number of bolt holes", 2, 36, "count"),
    "bolt_circle": Option(60, "Bolt circle diameter", 5, 950),
    "hole_size": Option("M6", "Hole size (M2-M12)", kind="size"),
    "countersink": Option(False, "Countersunk holes", kind="flag"),
}


def _flange(values: dict[str, Any]) -> dict[str, Any]:
    numeric = ["outer_diameter", "bore", "thickness", "bolts", "bolt_circle"]
    features = [
        {
            "id": "disc",
            "type": "cylinder",
            "diameter": "outer_diameter",
            "height": "thickness",
        },
        {
            "id": "bore_hole",
            "type": "cut",
            "on": "disc.top",
            "profile": {"shape": "circle", "diameter": "bore"},
        },
        _hole(
            "bolt_holes",
            "disc.top",
            values,
            {"circle": {"count": "bolts", "diameter": "bolt_circle"}},
            **({"style": "countersink"} if values["countersink"] else {}),
        ),
    ]
    return {
        "schema_version": 1,
        "name": "Flange",
        "parameters": _parameters(_FLANGE, values, numeric),
        "features": features,
    }


_STANDOFF = {
    "across_flats": Option(5.5, "Across flats", 2, 50),
    "length": Option(20, "Length", 1, 300),
    "thread": Option("M3", "Thread (M2-M12)", kind="size"),
    "chamfer": Option(0.4, "End chamfer (0 for none)", 0, 5),
}


def _standoff(values: dict[str, Any]) -> dict[str, Any]:
    numeric = ["across_flats", "length"]
    features: list[dict[str, Any]] = [
        {
            "id": "body",
            "type": "extrude",
            "plane": "XY",
            "profile": {
                "shape": "regular_polygon",
                "sides": 6,
                "across_flats": "across_flats",
            },
            "distance": "length",
        },
        {
            "id": "thread_hole",
            "type": "hole",
            "on": "body.top",
            "size": values["thread"],
            "fit": "tap",
        },
    ]
    if values["chamfer"] > 0:
        numeric.append("chamfer")
        features += [
            {
                "id": "top_chamfer",
                "type": "chamfer",
                "edges": {"kind": "loop", "face": "body.top", "loop": "outer"},
                "distance": "chamfer",
            },
            {
                "id": "bottom_chamfer",
                "type": "chamfer",
                "edges": {"kind": "loop", "face": "body.bottom", "loop": "outer"},
                "distance": "chamfer",
            },
        ]
    return {
        "schema_version": 1,
        "name": "Hex standoff",
        "parameters": _parameters(_STANDOFF, values, numeric),
        "features": features,
    }


TEMPLATES: dict[str, Template] = {
    "plate": Template(
        "A rectangular plate, optionally with rounded corners and a grid of holes.",
        _PLATE,
        _plate,
    ),
    "mounting_plate": Template(
        "A plate with rounded corners and a grid of counterbored holes for socket head screws.",
        _MOUNTING_PLATE,
        lambda values: _plate(values, "Mounting plate"),
    ),
    "l_bracket": Template(
        "An L-bracket: a base and an upright, with holes in both and a rounded inside corner.",
        _L_BRACKET,
        _l_bracket,
    ),
    "t_bracket": Template(
        "A T-bracket: a base with a stem in the middle, holes either side, rounded inside corners.",
        _T_BRACKET,
        _t_bracket,
    ),
    "flange": Template(
        "A round flange with a centre bore and a circle of bolt holes.",
        _FLANGE,
        _flange,
    ),
    "standoff": Template(
        "A hexagonal standoff, tapped through for a screw, with chamfered ends.",
        _STANDOFF,
        _standoff,
    ),
}


def template_spec(name: str, options: dict[str, Any] | None = None) -> dict[str, Any]:
    """The spec a template writes, with ``options`` overriding its defaults.

    Returns raw data, to be checked with ``spec.load_spec``. SpecError if the
    template or an option is unknown, or an option has the wrong kind of value.
    """
    if name not in TEMPLATES:
        close = difflib.get_close_matches(name, list(TEMPLATES), n=1)
        raise SpecError.single(
            "template",
            f"'{name}' is not a template",
            f"did you mean '{close[0]}'?"
            if close
            else f"templates: {', '.join(TEMPLATES)}",
        )
    template = TEMPLATES[name]
    values: dict[str, Any] = {
        key: option.default for key, option in template.options.items()
    }
    issues: list[SpecIssue] = []
    for key, value in (options or {}).items():
        option = template.options.get(key)
        if option is None:
            close = difflib.get_close_matches(key, list(template.options), n=1)
            issues.append(
                SpecIssue(
                    f"template_parameters.{key}",
                    f"'{name}' has no option '{key}'",
                    f"did you mean '{close[0]}'?"
                    if close
                    else f"options: {', '.join(template.options)}",
                )
            )
        elif problem := _option_problem(option, value):
            issues.append(SpecIssue(f"template_parameters.{key}", problem))
        else:
            values[key] = value
    if issues:
        raise SpecError(issues)
    return template.build(values)


def _option_problem(option: Option, value: Any) -> str | None:
    if option.kind == "flag":
        return (
            None if isinstance(value, bool) else f"must be true or false, got {value!r}"
        )
    if option.kind == "size":
        allowed = (*SIZES, "none") if option.default == "none" else SIZES
        return (
            None
            if value in allowed
            else f"must be one of {', '.join(allowed)}, got {value!r}"
        )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"must be a number, got {value!r}"
    if option.kind == "count" and not float(value).is_integer():
        return f"must be a whole number, got {value:g}"
    return None


def describe_templates() -> list[dict[str, Any]]:
    """Every template with its options, for the agent to choose from."""
    return [
        {
            "template": name,
            "description": template.description,
            "options": {
                key: {
                    "default": option.default,
                    "label": option.label,
                    "min": option.min,
                    "max": option.max,
                }
                for key, option in template.options.items()
            },
        }
        for name, template in TEMPLATES.items()
    ]
