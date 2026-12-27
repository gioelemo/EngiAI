"""``validate_prompts.py`` finds the generator's file and accepts its prompts.

It used to build its own file name without the style and seed, so it looked
for a file the generator never writes and the documented validation step
always failed with "File not found". Behind that, its numerical check still
expected an older prompt format ("17.5%", "Load condition:") and rejected
every prompt the generator now writes.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from benchmarks.problems.beams2d import validate_prompts  # noqa: E402
from benchmarks.problems.beams2d.generate_prompts import (  # noqa: E402
    PROMPT_STYLES,
    create_prompt_from_conditions,
)
from benchmarks.shared.problem_registry import get_problem_config  # noqa: E402
from benchmarks.shared.prompt_generation import (  # noqa: E402
    create_argument_parser,
    generated_prompt_file,
)

FLAG_SETS = [
    [],
    ["--samples", "5"],
    ["--split", "val", "--samples", "10"],
    ["--style", "workflow-random", "--seed", "42"],
]


@pytest.mark.unit
@pytest.mark.parametrize("problem", ["beams2d", "photonics2d", "thermoelastic2d"])
@pytest.mark.parametrize("seed", [None, 42])
def test_generated_file_is_the_one_evaluate_agent_loads(problem, seed):
    """evaluate_agent.py formats the registry template; the generator must match it."""
    expected = get_problem_config(problem).prompt_file_template.format(
        problem=problem,
        split="test",
        style="full",
        n_samples=5,
        seed=seed if seed is not None else 0,
    )
    written = generated_prompt_file(problem, 5, "test", "full", seed)

    assert written.name == expected
    assert (
        written.parent
        == project_root / "benchmarks" / "problems" / problem / "data" / "generated"
    )


@pytest.mark.unit
@pytest.mark.parametrize("flags", FLAG_SETS)
def test_validator_reads_the_file_the_generator_writes(flags):
    """Same flags on both commands, same file -- defaults included."""
    generator_args = create_argument_parser("beams2d", list(PROMPT_STYLES)).parse_args(
        flags
    )
    validator_args = validate_prompts.parse_arguments(flags)

    written = generated_prompt_file(
        "beams2d",
        generator_args.samples,
        generator_args.split,
        generator_args.style,
        generator_args.seed,
    )

    assert validate_prompts.prompt_file(validator_args) == written


def _prompt(style, volfrac=0.175):
    example = {
        "volfrac": volfrac,
        "forcedist": 0.65,
        "rmin": 2.0,
        "c": 100.0,
        "optimal_design": np.zeros((10, 10)),
        "example_id": 0,
    }
    prompt = create_prompt_from_conditions(
        example, include_target=True, prompt_style=style, seed=42
    )
    # generate_prompts_from_huggingface adds the row after the creator returns.
    prompt["dataset_row"] = 7
    return prompt


@pytest.mark.unit
@pytest.mark.parametrize("style", list(PROMPT_STYLES))
@pytest.mark.parametrize("volfrac", [0.175, 0.3])
def test_validator_accepts_every_generated_style(style, volfrac):
    summary = validate_prompts.validate_prompt_dataset([_prompt(style, volfrac)])

    assert summary["failed_prompts"] == []


@pytest.mark.unit
def test_numerical_check_catches_a_value_the_prompt_does_not_state():
    prompt = _prompt("full", volfrac=0.35)
    prompt["conditions"]["volfrac"] = 0.3  # "0.3" appears only inside "0.35"

    result = validate_prompts.validate_numerical_accuracy(prompt)

    assert not result["passed"]
    assert result["errors"] == ["Volume fraction 0.3 not found in prompt text"]


@pytest.mark.unit
@pytest.mark.parametrize("row", ["absent", None])
def test_completeness_requires_the_dataset_row(row):
    """A file evaluate_agent.py would refuse does not pass validation either."""
    prompt = _prompt("full")
    if row == "absent":
        del prompt["dataset_row"]
    else:
        prompt["dataset_row"] = row

    result = validate_prompts.validate_completeness(prompt)

    assert not result["passed"]
    assert result["errors"] == [
        "Missing required field: dataset_row (the file predates it: regenerate it)"
    ]
