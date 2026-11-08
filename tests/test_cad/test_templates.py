"""Templates write ordinary, valid specs whose dimensions can be edited."""

from __future__ import annotations

import pytest

from src.cad.errors import SpecError
from src.cad.fasteners import FASTENERS, counterbore, hole_diameter
from src.cad.materials import MATERIALS, mass_g
from src.cad.spec import load_spec, resolve
from src.cad.templates import TEMPLATES, describe_templates, template_spec

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_every_template_loads_with_its_defaults(name):
    spec = load_spec(template_spec(name))

    resolve(spec)
    assert spec.parameters, "a template's dimensions must be editable parameters"
    assert all(p.value is not None or p.expr for p in spec.parameters.values())


@pytest.mark.parametrize(
    ("name", "options", "features"),
    [
        ("plate", {}, ["plate"]),
        (
            "plate",
            {"hole_size": "M4", "corner_radius": 3},
            ["plate", "corners", "holes"],
        ),
        (
            "l_bracket",
            {"fillet": 0},
            ["base", "upright", "base_holes", "upright_holes"],
        ),
        ("standoff", {"chamfer": 0}, ["body", "thread_hole"]),
    ],
)
def test_options_switch_features_on_and_off(name, options, features):
    assert [f.id for f in load_spec(template_spec(name, options)).features] == features


def test_hole_counts_are_parameters_so_they_can_be_edited():
    spec = load_spec(template_spec("l_bracket", {"holes": 3}))

    assert spec.parameters["holes"].kind == "count"
    assert [len(f.instances) for f in resolve(spec).features if f.instances] == [3, 3]


def test_structure_choices_are_made_when_the_template_is_filled_in():
    flange = load_spec(template_spec("flange", {"countersink": True}))
    plate = load_spec(template_spec("mounting_plate"))

    assert (
        next(f for f in flange.features if f.id == "bolt_holes").style == "countersink"
    )
    assert next(f for f in plate.features if f.id == "holes").style == "counterbore"


def test_unknown_templates_and_options_are_refused_with_suggestions():
    with pytest.raises(SpecError, match="did you mean 'l_bracket'"):
        template_spec("l_braket")
    with pytest.raises(SpecError) as error:
        template_spec(
            "plate",
            {
                "widht": 5,  # codespell:ignore
                "holes_u": 2.5,
                "counterbore": "yes",
                "hole_size": "M7",
            },  # codespell:ignore
        )

    assert (
        error.value.as_list()
        == [
            "template_parameters.widht: 'plate' has no option 'widht' (did you mean 'width'?)",  # codespell:ignore
            "template_parameters.holes_u: must be a whole number, got 2.5",
            "template_parameters.counterbore: must be true or false, got 'yes'",
            "template_parameters.hole_size: must be one of M2, M2.5, M3, M4, M5, M6, M8, M10, M12, none, got 'M7'",
        ]
    )


def test_an_option_out_of_range_is_refused_by_the_spec_not_silently_clamped():
    with pytest.raises(SpecError, match="below its minimum"):
        load_spec(template_spec("l_bracket", {"thickness": 0.1}))


def test_the_agent_can_list_every_template_and_option():
    listed = {entry["template"]: entry for entry in describe_templates()}

    assert set(listed) == set(TEMPLATES)
    assert listed["flange"]["options"]["bolts"]["default"] == 6


# --- Reference tables -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "fit", "diameter"),
    [
        ("M3", "close", 3.2),
        ("M3", "normal", 3.4),
        ("M6", "normal", 6.6),
        ("M8", "loose", 10.0),
        ("M12", "normal", 13.5),
        ("M6", "tap", 5.0),
        ("M10", "tap", 8.5),
    ],
)
def test_iso_273_clearance_and_tap_drill_diameters(size, fit, diameter):
    assert hole_diameter(size, fit) == diameter


def test_every_size_has_a_seat_wider_than_its_hole():
    for size, fastener in FASTENERS.items():
        cbore_diameter, cbore_depth = counterbore(size)
        assert cbore_diameter > fastener.clearance["loose"], size
        assert fastener.csk_diameter > fastener.clearance["loose"], size
        assert cbore_depth > fastener.head_height, size


def test_mass_follows_the_density():
    assert mass_g(1000.0, "PLA") == pytest.approx(MATERIALS["PLA"].density_g_cm3)
    assert mass_g(1000.0, "steel") == pytest.approx(7.85)
