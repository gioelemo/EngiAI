"""The part spec: what loads, what is refused, and how the refusal reads.

The messages are part of the contract: the agent fixes a spec from them, so
each must name where the problem is and, where it can, what was meant.
"""

from __future__ import annotations

import copy
import json
import math

import pytest

from src.cad.errors import SpecError
from src.cad.spec import MAX_INSTANCES, load_spec, resolve, spec_hash

pytestmark = pytest.mark.unit

L_BRACKET = {
    "schema_version": 1,
    "name": "L-bracket",
    "units": "mm",
    "material": "PLA",
    "parameters": {
        "width": {"value": 80, "min": 20, "max": 300},
        "depth": {"value": 50},
        "height": {"value": 40},
        "t": {"value": 3, "min": 1, "max": 20},
        "inset": {"value": 15},
        "r": {"value": 3},
    },
    "features": [
        {
            "id": "base",
            "type": "box",
            "length": "width",
            "width": "depth",
            "height": "t",
        },
        {
            "id": "upright",
            "type": "box",
            "on": "base.top",
            "align": {"v": "max"},
            "length": "width",
            "width": "t",
            "height": "height",
        },
        {
            "id": "base_holes",
            "type": "hole",
            "on": "base.top",
            "size": "M6",
            "positions": {"points": [["-(width/2-inset)", 0], ["width/2-inset", 0]]},
        },
        {
            "id": "up_holes",
            "type": "hole",
            "on": "upright.-y",
            "size": "M6",
            "positions": {"points": [["-(width/2-inset)", 0], ["width/2-inset", 0]]},
        },
        {
            "id": "bend",
            "type": "fillet",
            "edges": {"kind": "between", "features": ["base", "upright"]},
            "radius": "r",
        },
    ],
}


def _issues(data):
    with pytest.raises(SpecError) as error:
        load_spec(data)
    return error.value.as_list()


def _with(change):
    data = copy.deepcopy(L_BRACKET)
    change(data)
    return data


# --- What loads -----------------------------------------------------------------------------


def test_the_example_loads_and_resolves():
    resolved = resolve(load_spec(L_BRACKET))

    assert resolved.parameters["width"] == 80
    holes = next(f for f in resolved.features if f.id == "base_holes")
    assert holes.instances == [(-25.0, 0.0), (25.0, 0.0)]
    assert holes.values["size"] == "M6"


def test_a_grid_is_centred_on_its_point():
    spec = _with(
        lambda d: d["features"][2].update(
            positions={
                "grid": {
                    "count_u": 3,
                    "count_v": 2,
                    "pitch_u": 10,
                    "pitch_v": 20,
                    "center": [5, 0],
                }
            }
        )
    )

    holes = resolve(load_spec(spec)).features[2]

    assert sorted(holes.instances) == [
        (-5, -10),
        (-5, 10),
        (5, -10),
        (5, 10),
        (15, -10),
        (15, 10),
    ]


def test_a_circle_pattern_starts_at_its_angle():
    spec = _with(
        lambda d: d["features"][2].update(
            positions={"circle": {"count": 4, "diameter": 20, "start_angle": 90}}
        )
    )

    instances = resolve(load_spec(spec)).features[2].instances

    expected = [(0, 10), (-10, 0), (0, -10), (10, 0)]
    assert all(math.dist(a, b) < 1e-9 for a, b in zip(instances, expected, strict=True))


def test_derived_parameters_resolve_in_dependency_order():
    spec = _with(
        lambda d: d["parameters"].update(a={"expr": "b * 2"}, b={"expr": "width / 4"})
    )

    assert resolve(load_spec(spec)).parameters["a"] == 40


def test_the_hash_ignores_key_order_but_not_values():
    shuffled = json.loads(json.dumps(L_BRACKET, sort_keys=True))
    changed = _with(lambda d: d["parameters"]["width"].update(value=81))

    assert spec_hash(load_spec(shuffled)) == spec_hash(load_spec(L_BRACKET))
    assert spec_hash(load_spec(changed)) != spec_hash(load_spec(L_BRACKET))


# --- Structure ------------------------------------------------------------------------------


def test_a_misspelt_field_is_named_with_a_suggestion():
    def misspell(d):
        d["features"][4]["radious"] = d["features"][4].pop("radius")

    issues = _issues(_with(misspell))

    assert "features[4] (fillet 'bend').radius: is required" in issues
    assert (
        "features[4] (fillet 'bend'): unknown field 'radious' (did you mean 'radius'?)"
        in issues
    )


def test_an_unknown_feature_type_lists_the_types():
    issues = _issues(
        _with(
            lambda d: d["features"].append({"id": "x", "type": "hol", "on": "base.top"})
        )
    )

    assert issues == [
        "features[5] (hol 'x'): 'hol' is not one of 'box', 'cylinder', 'extrude', "
        "'design', 'cut', 'hole', 'fillet', 'chamfer'"
    ]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda d: d["features"][2].update(size="M7"), "size: Input should be 'M2'"),
        (lambda d: d["features"][2].update(on="base.side"), "is not a face reference"),
        (lambda d: d["features"][2].update(id="Holes"), "is not a valid name"),
        (lambda d: d["features"][0].update(length=True), "not true/false"),
        (
            lambda d: d["features"][0].update(length="width +"),
            "is not a valid expression",
        ),
        (lambda d: d["features"][2].update(diameter=6), "exactly one of 'size'"),
        (
            lambda d: d["features"][2].update(style="counterbore", csk_diameter=9),
            "countersink diameter",
        ),
        (lambda d: d["parameters"]["t"].update(expr="width"), "exactly one of 'value'"),
        (lambda d: d["parameters"]["t"].update(min=5, max=2), "min 5 above max 2"),
        (lambda d: d.update(units="inch"), "units: Input should be 'mm'"),
        (
            lambda d: d["features"][2]["positions"].update(points=[{"u": 0, "v": 0}]),
            "positions.points[0]: must be [u, v], a list of numbers or expressions "
            "(for example [0, 12.5])",
        ),
        (lambda d: d["features"][1].update(at=[5]), "at: must be [u, v]"),
    ],
)
def test_structural_mistakes_are_located(change, expected):
    assert any(expected in issue for issue in _issues(_with(change))), _issues(
        _with(change)
    )


def test_every_structural_problem_is_reported_at_once():
    def two(d):
        d["features"][2]["size"] = "M7"
        d["features"][1].pop("height")

    assert len(_issues(_with(two))) == 2


# --- References -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            lambda d: d["features"].insert(
                0, {"id": "h", "type": "hole", "on": "part.top", "size": "M3"}
            ),
            "the first feature must be a body",
        ),
        (
            lambda d: d["features"][0].update(on="part.top"),
            "the first body has nothing to sit on",
        ),
        (
            lambda d: d["features"][1].update(on="up_holes.top"),
            "refers to 'up_holes', which is not an earlier feature",
        ),
        (lambda d: d["features"][1].update(on="bsae.top"), "did you mean 'base'?"),
        (
            lambda d: d["features"].append(
                {"id": "x", "type": "hole", "on": "bend.top", "size": "M3"}
            ),
            "a fillet, which has no faces",
        ),
        (lambda d: d["features"][3].update(id="base"), "repeats the id 'base'"),
        (
            lambda d: d["features"][4].update(
                edges={"kind": "between", "features": ["base", "nope"]}
            ),
            "refers to 'nope'",
        ),
        (
            lambda d: d["features"].append(
                {
                    "id": "x",
                    "type": "chamfer",
                    "edges": {"kind": "feature", "feature": "bend"},
                    "distance": 1,
                }
            ),
            "refers to 'bend', a fillet, whose edges cannot be selected",
        ),
        (
            lambda d: d["features"][4].update(
                edges={"kind": "between", "features": ["base", "base"]}
            ),
            "needs two different features, got 'base' twice",
        ),
        (
            lambda d: d["features"][4].update(
                edges={"kind": "between", "features": ["base", "part"]}
            ),
            "'part' is the whole part, not one feature",
        ),
        (
            lambda d: d["features"].append(
                {
                    "id": "x",
                    "type": "fillet",
                    "edges": {"kind": "parallel", "axis": "z", "of": "base_holes"},
                    "radius": 1,
                }
            ),
            "refers to 'base_holes', a hole; 'of' takes a body or 'part' (for the edges "
            'the hole made, use {"kind": "feature", "feature": "base_holes"})',
        ),
        (lambda d: d["parameters"].update(pi={"value": 3}), "'pi' is reserved"),
        (lambda d: d["features"][4].update(id="part"), "'part' is reserved"),
    ],
)
def test_references_must_point_backwards_at_bodies(change, expected):
    assert any(expected in issue for issue in _issues(_with(change))), _issues(
        _with(change)
    )


# --- Values -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            lambda d: d["parameters"]["t"].update(value=30),
            "parameters.t: 30 is above its maximum 20",
        ),
        (
            lambda d: d["parameters"].update(n={"value": 2.5, "kind": "count"}),
            "must be a whole number",
        ),
        (
            lambda d: d["parameters"].update(a={"expr": "b"}, b={"expr": "a"}),
            "depends on itself: a → b → a",
        ),
        (
            lambda d: d["parameters"].update(
                a={"expr": "widht * 2"}  # codespell:ignore
            ),  # codespell:ignore
            "unknown parameter 'widht'",  # codespell:ignore
        ),
        (lambda d: d["features"][0].update(height=0), "must be above 0"),
        (lambda d: d["features"][0].update(length=2500), "at most 2000"),
        (
            lambda d: d["features"][0].update(length="width - 100"),
            "'width - 100' = -20 mm must be above 0",
        ),
        (lambda d: d["features"][2].update(depth="t/0"), "divides by zero"),
        (
            lambda d: d["features"].append(
                {
                    "id": "c",
                    "type": "cut",
                    "on": "base.top",
                    "profile": {
                        "shape": "rect",
                        "length": 10,
                        "width": 6,
                        "corner_radius": 3,
                    },
                }
            ),
            "under half of the shorter side",
        ),
        (
            lambda d: d["features"].append(
                {
                    "id": "c",
                    "type": "cut",
                    "on": "base.top",
                    "profile": {"shape": "slot", "length": 5, "width": 6},
                }
            ),
            "must exceed its width",
        ),
        (
            lambda d: d["features"].append(
                {
                    "id": "c",
                    "type": "cut",
                    "on": "base.top",
                    "profile": {
                        "shape": "regular_polygon",
                        "sides": 20,
                        "across_flats": 6,
                    },
                }
            ),
            "whole number from 1 to 100|3 to 12",
        ),
        (
            lambda d: d["features"][2].update(
                positions={"grid": {"count_u": 3, "pitch_u": 0}}
            ),
            "every hole along u would be in the same place",
        ),
        (
            lambda d: d["features"][2].update(style="counterbore", cbore_diameter=5),
            "must exceed the hole's 6.6 mm",
        ),
        (
            lambda d: d["features"][2].update(style="countersink", csk_angle=150),
            "countersinks are 60 to 120",
        ),
    ],
)
def test_values_are_checked_against_their_ranges(change, expected):
    import re

    issues = _issues(_with(change))
    assert any(re.search(expected, issue) for issue in issues), issues


def test_a_failed_value_does_not_add_a_second_misleading_message():
    issues = _issues(
        _with(
            lambda d: d["features"].append(
                {
                    "id": "c",
                    "type": "cut",
                    "on": "base.top",
                    "profile": {
                        "shape": "rect",
                        "length": 10,
                        "width": "t/0",
                        "corner_radius": 6,
                    },
                }
            )
        )
    )

    assert issues == ["features[5] (cut 'c').profile.width: 't/0' divides by zero"]


def test_too_many_placed_holes_are_refused():
    spec = _with(
        lambda d: d["features"][2].update(
            positions={
                "grid": {"count_u": 21, "count_v": 20, "pitch_u": 1, "pitch_v": 1}
            }
        )
    )

    assert f"limit is {MAX_INSTANCES}" in " ".join(_issues(spec))


def test_a_spec_must_be_an_object():
    assert _issues(["not", "a", "spec"]) == ["spec: must be an object, got list"]
