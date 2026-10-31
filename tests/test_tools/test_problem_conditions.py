"""How tool parameters become an EngiBench config, per problem.

The golden table pins beams2d and photonics2d to the configs the builder this
module replaced produced, captured before the change: the paper's benchmarks
were scored on those exact mappings.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytest.importorskip("engibench")

from src.tools.problem_conditions import (
    BOUNDARY_CONDITIONS_KEY,
    array_condition_keys,
    boundary_condition_arrays,
    build_problem_config,
    conditions_for_display,
    preset_name,
    scalar_condition_keys,
)
from src.tools.problems import PROBLEM_CLASSES

_MASKS = ["fixed_elements", "force_elements_x", "force_elements_y", "heatsink_elements"]


def _build(
    problem: str, problem_config: dict[str, Any] | None = None, **flat: Any
) -> Any:
    return build_problem_config(problem, PROBLEM_CLASSES[problem], problem_config, flat)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("problem", "problem_config", "flat", "expected"),
    [
        (
            "beams2d",
            None,
            {"volume_fraction": 0.4, "force_distance": 0.2, "rmin": 2.0},
            {"volfrac": 0.4, "forcedist": 0.2, "rmin": 2.0},
        ),
        (
            "beams2d",
            None,
            {"volfrac": 0.35, "forcedist": 0.5, "rmin": 3.0},
            {"volfrac": 0.35, "forcedist": 0.5, "rmin": 3.0},
        ),
        ("beams2d", None, {"volume_fraction": 0.4, "volfrac": 0.3}, {"volfrac": 0.3}),
        ("beams2d", None, {"volfrac": None, "rmin": None}, {}),
        (
            "photonics2d",
            None,
            {"lambda1": 1.2, "lambda2": 1.3, "blur_radius": 2.0},
            {"lambda1": 1.2, "lambda2": 1.3, "blur_radius": 2.0},
        ),
        (
            "beams2d",
            {"volfrac": 0.4, "rmin": 2.0, "forcedist": 0.2},
            {},
            {"volfrac": 0.4, "rmin": 2.0, "forcedist": 0.2},
        ),
        (
            "beams2d",
            {"volume_fraction": 0.4, "filter_radius": 2.5, "load_position": 0.1},
            {},
            {"volfrac": 0.4, "rmin": 2.5, "forcedist": 0.1},
        ),
        (
            "beams2d",
            {
                "vol_frac": 0.3,
                "volume": 0.5,
                "force_dist": 0.3,
                "force_distribution": 0.4,
            },
            {},
            {"volfrac": 0.5, "forcedist": 0.4},
        ),
        (
            "photonics2d",
            {"wavelength1": 1.1, "wavelength_2": 1.4, "blur": 1.0},
            {},
            {"lambda1": 1.1, "lambda2": 1.4, "blur_radius": 1.0},
        ),
        (
            "photonics2d",
            {"wavelength_1": 1.1, "wavelength2": 1.4},
            {},
            {"lambda1": 1.1, "lambda2": 1.4},
        ),
        ("beams2d", {"volfrac": 0.4}, {"rmin": 9.0}, {"volfrac": 0.4}),
    ],
)
def test_legacy_problems_map_as_before(
    problem: str,
    problem_config: dict[str, Any] | None,
    flat: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    assert _build(problem, problem_config, **flat).config == expected


@pytest.mark.unit
def test_bookkeeping_keys_are_skipped_not_reported() -> None:
    """LLMs pad problem_config with keys that are not parameters at all."""
    built = _build(
        "beams2d",
        {
            "volfrac": 0.4,
            "problem_id": "beams2d",
            "problem_type": "beams2d",
            "seed": 3,
            "grid_size": 50,
            "save_path": "x",
            "save_result": True,
            "design_description": "d",
        },
    )

    assert built.config == {"volfrac": 0.4}
    assert built.ignored == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "name", ["volfrac", "volume_fraction", "volume_fraction_target"]
)
def test_thermoelastic_volume_fraction_reaches_its_own_name(name: str) -> None:
    """thermoelastic2d calls it volume_fraction_target; the shared names map onto it."""
    built = _build("thermoelastic2d", None, **{name: 0.25, "weight": 0.7, "rmin": 1.5})

    assert built.config == {"volume_fraction_target": 0.25, "weight": 0.7, "rmin": 1.5}
    assert built.ignored == []


@pytest.mark.unit
def test_another_problems_parameter_is_reported_not_passed() -> None:
    """beams2d rejected ``weight`` with a TypeError; now it is named back."""
    built = _build("thermoelastic2d", volfrac=0.3, forcedist=0.2)
    assert built.config == {"volume_fraction_target": 0.3}
    assert built.unknown == ["forcedist"]

    built = _build("beams2d", {"volfrac": 0.4, "weight": 0.5, "foo": 1})
    assert built.config == {"volfrac": 0.4}
    assert built.unknown == ["weight", "foo"]


@pytest.mark.unit
def test_flat_parameters_beside_problem_config_are_reported() -> None:
    """problem_config wins outright, as before; what it overrides is named."""
    built = _build("beams2d", {"volfrac": 0.4}, rmin=9.0, forcedist=None)

    assert built.config == {"volfrac": 0.4}
    assert built.shadowed == ["rmin"]
    assert built.unknown == []


@pytest.mark.unit
def test_a_preset_is_reported_for_a_problem_without_masks() -> None:
    assert _build("beams2d", volfrac=0.4, boundary_conditions="default").unknown == [
        BOUNDARY_CONDITIONS_KEY
    ]
    assert _build("thermoelastic2d", boundary_conditions="default").ignored == []


@pytest.mark.unit
def test_the_preset_is_read_from_either_place_nested_first() -> None:
    assert preset_name({BOUNDARY_CONDITIONS_KEY: "test:1"}, "default") == "test:1"
    assert preset_name({"volfrac": 0.3}, "test:2") == "test:2"
    assert preset_name(None, None) is None


@pytest.mark.unit
def test_conditions_split_into_values_and_masks() -> None:
    thermo = PROBLEM_CLASSES["thermoelastic2d"]
    assert scalar_condition_keys(thermo) == ["volume_fraction_target", "rmin", "weight"]
    assert array_condition_keys(thermo) == _MASKS
    assert array_condition_keys(PROBLEM_CLASSES["beams2d"]) == []
    # Beams3D builds its support and load masks from these; they are not inputs.
    beams3d = PROBLEM_CLASSES["beams3d"]
    assert scalar_condition_keys(beams3d) == [
        "volfrac",
        "rmin",
        "forcedist_x",
        "forcedist_y",
    ]
    assert array_condition_keys(beams3d) == []


@pytest.mark.unit
def test_conditions_with_required_masks_read_the_class_defaults() -> None:
    """thermoelastic3d's Conditions cannot be built bare: its masks are required."""
    thermo3d = PROBLEM_CLASSES["thermoelastic3d"]

    assert scalar_condition_keys(thermo3d) == ["volfrac", "rmin", "penal", "weight"]
    assert array_condition_keys(thermo3d) == [
        "fixed_elements",
        "force_elements_x",
        "force_elements_y",
        "force_elements_z",
        "heatsink_elements",
    ]


class _FakeProblem:
    """Stands in for a problem whose dataset has one test sample."""

    def __init__(self, row: dict[str, Any]) -> None:
        self.dataset = {"test": [row], "train": []}


def _sample_row() -> dict[str, Any]:
    rng = np.random.default_rng(0)
    return {key: (rng.random((65, 65)) > 0.99).astype(float).tolist() for key in _MASKS}


@pytest.mark.unit
@pytest.mark.parametrize("preset", [None, "default", " Default "])
def test_the_default_preset_leaves_engibench_defaults_alone(preset: str | None) -> None:
    thermo = PROBLEM_CLASSES["thermoelastic2d"]
    assert boundary_condition_arrays(thermo, _FakeProblem({}), preset) == {}


@pytest.mark.unit
def test_a_sample_preset_copies_that_samples_masks() -> None:
    row = _sample_row()

    arrays = boundary_condition_arrays(
        PROBLEM_CLASSES["thermoelastic2d"], _FakeProblem(row), "test:0"
    )

    assert list(arrays) == _MASKS
    for key in _MASKS:
        np.testing.assert_array_equal(arrays[key], np.array(row[key]))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("preset", "message"),
    [
        ("left", "use 'default' or a dataset sample"),
        ("test:", "use 'default' or a dataset sample"),
        ("test:-1", "use 'default' or a dataset sample"),
        ("holdout:0", "Unknown dataset split 'holdout'"),
        ("test:1", "index 1 is out of range"),
    ],
)
def test_a_bad_preset_says_what_is_wrong(preset: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        boundary_condition_arrays(
            PROBLEM_CLASSES["thermoelastic2d"], _FakeProblem(_sample_row()), preset
        )


@pytest.mark.unit
def test_masks_are_summarized_for_the_model() -> None:
    """A mask would be 4,225 numbers of context; values pass through."""
    thermo: Any = PROBLEM_CLASSES["thermoelastic2d"]
    conditions = thermo.conditions

    shown = conditions_for_display(conditions)

    assert shown["fixed_elements"] == "65x65 node mask, 3 nodes set"
    assert shown["force_elements_x"] == "65x65 node mask, 1 node set"
    assert shown["volume_fraction_target"] == conditions.volume_fraction_target


@pytest.mark.unit
def test_conditions_without_masks_are_returned_unchanged() -> None:
    """beams2d's tool output must not change shape."""
    beams: Any = PROBLEM_CLASSES["beams2d"]
    conditions = beams.Conditions(volfrac=0.4)

    assert conditions_for_display(conditions) is conditions
