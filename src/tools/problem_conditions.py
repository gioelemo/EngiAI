"""Turn the parameters an LLM passes into an EngiBench config, per problem.

The design tools take parameters two ways: as flat arguments
(``volfrac=0.4``) and as a ``problem_config`` dict. Both go through
:func:`build_problem_config`, which maps the aliases LLMs reach for onto the
problem's own EngiBench condition names. Anything it cannot use is returned in
``ignored`` for the tool to report, never dropped silently.

Two things differ by problem:

- **Names.** EngiBench names the same quantity differently across problems:
  thermoelastic2d's volume fraction is ``volume_fraction_target``, not
  ``volfrac``. ``_RENAMES`` maps the shared name onto the problem's own.
- **Array conditions.** thermoelastic2d's supports, loads and heat sinks are
  65x65 node masks (17x17x17 in thermoelastic3d), which nobody types into a chat. They come from a preset
  instead, named by ``boundary_conditions``: EngiBench's default layout, or
  the layout of a dataset sample (``"test:12"``).

Benchmark scorers read these exact tool arguments, so for beams2d and
photonics2d every valid input maps to the config it mapped to before this
module existed. ``tests/test_tools/test_problem_conditions.py`` pins that.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import numpy as np

# LLM name -> EngiBench name, shared by all problems.
_ALIASES = {
    # Beams2D
    "volume_fraction": "volfrac",
    "vol_frac": "volfrac",
    "volume": "volfrac",
    "force_distance": "forcedist",
    "force_distribution": "forcedist",  # backwards compat alias
    "force_dist": "forcedist",
    "load_position": "forcedist",
    "filter_radius": "rmin",
    # Photonics2D
    "wavelength1": "lambda1",
    "wavelength_1": "lambda1",
    "wavelength2": "lambda2",
    "wavelength_2": "lambda2",
    "blur": "blur_radius",
}

# Where a problem's EngiBench name differs from the shared one above.
_RENAMES: dict[str, dict[str, str]] = {
    "thermoelastic2d": {"volfrac": "volume_fraction_target"},
}

# Keys LLMs put in problem_config that are not problem parameters at all.
_SKIP_KEYS = {
    "problem_id",
    "grid_size",
    "problem_type",
    "seed",
    "save_result",
    "design_description",
    "save_path",
}

BOUNDARY_CONDITIONS_KEY = "boundary_conditions"
DEFAULT_PRESET = "default"


@dataclass(frozen=True)
class BuiltConfig:
    """An EngiBench config, and the parameter names that went unused.

    ``unknown`` names no condition of the problem. ``shadowed`` holds flat
    parameters left out because ``problem_config`` was given as well.
    """

    config: dict[str, Any]
    unknown: list[str] = field(default_factory=list)
    shadowed: list[str] = field(default_factory=list)

    @property
    def ignored(self) -> list[str]:
        return [*self.unknown, *self.shadowed]


@cache
def _condition_defaults(problem_class: type) -> dict[str, Any]:
    # thermoelastic3d's Conditions has required mask fields and cannot be built
    # bare; its class-level ``conditions`` holds the defaults instead. beams2d
    # has no class-level instance, only one per problem object.
    # is_dataclass is true for a dataclass class too, which asdict refuses.
    conditions = getattr(problem_class, "conditions", None)
    if (
        conditions is None
        or not dataclasses.is_dataclass(conditions)
        or isinstance(conditions, type)
    ):
        conditions = problem_class.Conditions()  # type: ignore[attr-defined]
    return dataclasses.asdict(conditions)


def scalar_condition_keys(problem_class: type) -> list[str]:
    """The conditions a caller sets by value; masks come from a preset."""
    return [
        key
        for key, value in _condition_defaults(problem_class).items()
        if not isinstance(value, np.ndarray)
    ]


def array_condition_keys(problem_class: type) -> list[str]:
    """The conditions that are arrays, set only through ``boundary_conditions``."""
    return [
        key
        for key, value in _condition_defaults(problem_class).items()
        if isinstance(value, np.ndarray)
    ]


def build_problem_config(
    problem_type: str,
    problem_class: type,
    problem_config: dict[str, Any] | None,
    flat_params: dict[str, Any],
) -> BuiltConfig:
    """Normalize the scalar parameters for ``problem_type``.

    ``problem_config`` wins outright when given: the flat parameters are then
    not merged in, as before, but reported as shadowed. The preset key is the
    exception, read from either place by :func:`preset_name`.
    """
    renames = _RENAMES.get(problem_type.lower(), {})
    accepted = set(scalar_condition_keys(problem_class))
    config: dict[str, Any] = {}
    unknown: list[str] = []

    def normalize(params: dict[str, Any]) -> None:
        for key, value in params.items():
            if value is None or key in _SKIP_KEYS or key == BOUNDARY_CONDITIONS_KEY:
                continue
            name = _ALIASES.get(key, key)
            name = renames.get(name, name)
            if name in accepted:
                config[name] = value
            else:
                unknown.append(key)

    shadowed: list[str] = []
    if problem_config:
        normalize(problem_config)
        shadowed = [
            key
            for key, value in flat_params.items()
            if value is not None and key != BOUNDARY_CONDITIONS_KEY
        ]
    else:
        normalize(flat_params)

    preset = preset_name(problem_config, flat_params.get(BOUNDARY_CONDITIONS_KEY))
    if preset is not None and not array_condition_keys(problem_class):
        unknown.append(BOUNDARY_CONDITIONS_KEY)
    return BuiltConfig(config, unknown, shadowed)


def preset_name(
    problem_config: dict[str, Any] | None, flat_value: str | None
) -> str | None:
    """The ``boundary_conditions`` preset, from ``problem_config`` or the flat argument."""
    nested = (problem_config or {}).get(BOUNDARY_CONDITIONS_KEY)
    return nested if nested is not None else flat_value


def boundary_condition_arrays(
    problem_class: type, problem: Any, preset: str | None
) -> dict[str, np.ndarray]:
    """Resolve a ``boundary_conditions`` preset into the problem's mask conditions.

    ``"default"`` (or no preset) returns nothing, so EngiBench applies its own
    defaults. ``"<split>:<index>"`` copies the masks of that dataset sample,
    which lets a design be compared with the sample's optimum.

    Raises:
        ValueError: If the preset is malformed or names a missing sample.
    """
    if preset is None or preset.strip().lower() == DEFAULT_PRESET:
        return {}
    split, sep, index = preset.strip().partition(":")
    if not sep or not index.isdigit():
        msg = (
            f"Unknown boundary_conditions {preset!r}: use 'default' or a dataset "
            "sample as '<split>:<index>', e.g. 'test:12'."
        )
        raise ValueError(msg)
    dataset = problem.dataset
    if split not in dataset:
        msg = f"Unknown dataset split {split!r}: use one of {', '.join(dataset)}."
        raise ValueError(msg)
    rows = dataset[split]
    if int(index) >= len(rows):
        msg = (
            f"The {split} split has {len(rows)} samples; index {index} is out of range."
        )
        raise ValueError(msg)
    row = rows[int(index)]
    return {key: np.array(row[key]) for key in array_condition_keys(problem_class)}


def conditions_for_display(conditions: Any) -> Any:
    """``conditions`` as a tool should return them, with masks summarized.

    A 65x65 mask would put 4,225 numbers into the model's context for one
    field. Conditions without arrays are returned unchanged, so beams2d and
    photonics2d output stays as it was.
    """
    values = dataclasses.asdict(conditions)
    if not any(isinstance(value, np.ndarray) for value in values.values()):
        return conditions
    return {
        key: _describe_mask(value) if isinstance(value, np.ndarray) else value
        for key, value in values.items()
    }


def _describe_mask(mask: np.ndarray) -> str:
    shape = "x".join(str(n) for n in mask.shape)
    count = int(np.count_nonzero(mask))
    return f"{shape} node mask, {count} node{'' if count == 1 else 's'} set"
