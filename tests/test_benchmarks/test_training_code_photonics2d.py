"""Tests for the second training-code problem, ``training_code_photonics2d``.

PR3 registers a second problem for the training-code authoring benchmark. Its
prompts are PROBLEM-NEUTRAL (they name no problem and state no problem-specific
detail -- the harness injects ``TRAINING_CODE_PROBLEM_ID``), and its registry
entry is a clone of ``training_code_beams2d`` apart from the name + prompt-file
stem. These tests pin all three guarantees: registration parity, prompt
neutrality, and task-structure parity with the beams2d set (so the two problems
stay methodologically comparable).

Prompts are generated in-memory via ``create_training_code_prompts`` (the
committed generator is the source of truth; the JSONs under ``data/generated``
are gitignored build artifacts), so these tests never depend on on-disk files.
"""

from __future__ import annotations

import re

import pytest

from benchmarks.problems.training_code_beams2d.generate_prompts import (
    create_training_code_prompts as beams_prompts,
)
from benchmarks.problems.training_code_photonics2d.generate_prompts import (
    create_training_code_prompts as photon_prompts,
)
from benchmarks.shared.problem_registry import get_problem_config

_FOCUS_STYLES = ["t2-terse", "t4-terse", "t6v2-terse"]

# Anything that would betray the SPECIFIC problem in the agent-visible prompt.
# Architectural template constants (the cGAN's fixed 100x100 working resolution,
# conv feature-map dims, "3 for RGB" channel note) are template-inherent and
# identical across problems, so they are deliberately NOT matched here.
_PROBLEM_LEAK = re.compile(
    r"beams|photonic|cantilever|volfrac|volume fraction|topology[- ]opt|"
    r"lambda1|lambda2|blur_radius|\(\s*50\s*,\s*100\s*\)|\(\s*120\s*,\s*120\s*\)",
    re.IGNORECASE,
)


@pytest.mark.unit
def test_photonics_registered_as_training_code_clone() -> None:
    """The registry entry clones beams2d apart from name + prompt-file stem."""
    photon = get_problem_config("training_code_photonics2d")
    beams = get_problem_config("training_code_beams2d")
    assert photon.primary_scorer == "training_code"
    assert photon.dataset_name == ""
    assert photon.objectives == []
    # Problem-agnostic archetype fields must be identical to beams2d.
    assert [c.name for c in photon.conditions] == [c.name for c in beams.conditions]
    assert photon.score_categories == beams.score_categories
    # Only the identity differs.
    assert photon.name == "training_code_photonics2d"
    assert (
        photon.prompt_file_template
        == "training_code_photonics2d_prompts_5_samples_{split}_{style}.json"
    )


@pytest.mark.unit
@pytest.mark.parametrize("style", _FOCUS_STYLES)
def test_prompts_are_one_per_seed_and_stamped_photonics(style: str) -> None:
    """Each focused-subset style yields 5 prompts (seeds 1..5) stamped photonics."""
    prompts = photon_prompts(style)
    assert [p["conditions"]["seed"] for p in prompts] == [1, 2, 3, 4, 5]
    for p in prompts:
        # Bookkeeping metadata still identifies the problem (not agent-visible).
        assert p["metadata"]["problem_type"] == "training_code_photonics2d"
        assert p["conditions"]["problem_id"] == "photonics2d"


@pytest.mark.unit
@pytest.mark.parametrize("style", _FOCUS_STYLES)
def test_prompts_name_no_problem(style: str) -> None:
    """Core PR3 guarantee: no problem name / problem detail in any prompt body."""
    for p in photon_prompts(style):
        match = _PROBLEM_LEAK.search(p["prompt"])
        assert match is None, (
            f"{style} ex{p['example_id']} leaks problem detail: {match.group(0)!r}"
        )


@pytest.mark.unit
@pytest.mark.parametrize("style", _FOCUS_STYLES)
def test_task_structure_matches_beams2d(style: str) -> None:
    """Parity: the authoring TASK is identical to beams2d -- only naming differs.

    The tool workflow, blanked regions, capability, and tier/verbosity are the
    task-defining fields; if these match, the two problems are the same task
    posed on different physics (the cross-problem comparison the paper makes).
    """
    photon = photon_prompts(style)
    beams = beams_prompts(style)
    assert len(photon) == len(beams)
    for p, b in zip(photon, beams, strict=True):
        pm, bm = p["metadata"], b["metadata"]
        assert pm["tier"] == bm["tier"]
        assert pm["verbosity"] == bm["verbosity"]
        assert pm["blanked_regions"] == bm["blanked_regions"]
        assert pm["capability"] == bm["capability"]
        assert p["optimal_tool_calls"] == b["optimal_tool_calls"]
        assert p["optimal_call_count"] == b["optimal_call_count"]
