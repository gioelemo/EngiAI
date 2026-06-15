"""Tests for benchmarks/problems/training_code_beams2d/generate_prompts.py.

The prompt-assembly logic is exercised with an injected dummy template so most
tests don't read the source-of-truth from disk. They confirm the tier/verbosity
matrix, the output JSON schema, and that the terse vs verbose contracts differ.
A separate test exercises the real blanker-backed default loader.
"""

from __future__ import annotations

import pytest

from benchmarks.problems.training_code_beams2d.generate_prompts import (
    PROMPT_STYLES,
    SEEDS,
    TIERS,
    VERBOSITIES,
    create_training_code_prompts,
)

_DUMMY_TEMPLATE = "# dummy blanked template\n<FILL HERE>\n"


def _dummy_loader(_tier: str) -> str:
    return _DUMMY_TEMPLATE


@pytest.mark.unit
def test_prompt_styles_cover_tier_by_verbosity_matrix() -> None:
    """Every (tier, verbosity) pair is a registered style, and nothing else."""
    expected = {f"{tier}-{v}" for tier in TIERS for v in VERBOSITIES}
    assert set(PROMPT_STYLES) == expected


@pytest.mark.unit
@pytest.mark.parametrize("style", sorted(PROMPT_STYLES))
def test_each_style_generates_one_prompt_per_seed(style: str) -> None:
    """Each style yields exactly len(SEEDS) prompts with the expected schema."""
    prompts = create_training_code_prompts(style, template_loader=_dummy_loader)
    assert len(prompts) == len(SEEDS)

    seeds_seen = []
    for i, p in enumerate(prompts):
        assert p["prompt_style"] == style
        assert p["example_id"] == i
        assert p["dataset_split"] == "test"
        # Embedded template + the tier contract are present in the prompt text.
        assert "<FILL HERE>" in p["prompt"]
        cond = p["conditions"]
        assert cond["problem_id"] == "beams2d"
        assert cond["algorithm"] == "cgan_cnn_2d"
        tier = style.rsplit("-", 1)[0]
        verbosity = style.rsplit("-", 1)[1]
        assert cond["tier"] == tier
        assert cond["verbosity"] == verbosity
        meta = p["metadata"]
        assert meta["problem_type"] == "training_code_beams2d"
        assert meta["blanked_regions"] == TIERS[tier]["blanked_regions"]
        assert meta["success_criteria"] == "training_code_completion"
        # Efficiency-scoring fields must be present so evaluate_agent.py does
        # not fall back to its optimize/simulate/render default sequence.
        assert "optimal_tool_calls" in p
        assert "optimal_call_count" in p
        assert p["optimal_call_count"] == len(p["optimal_tool_calls"])
        seeds_seen.append(cond["seed"])

    assert seeds_seen == SEEDS


@pytest.mark.unit
@pytest.mark.parametrize("style", sorted(PROMPT_STYLES))
def test_prompt_requires_evaluate_model_tool(style: str) -> None:
    """The prose must require the ``evaluate_model`` tool and forbid a DIY
    evaluation. Without this the agent computes its own metrics and the scorer's
    ``model_quality`` (0.55) reads False even when training succeeded."""
    text = create_training_code_prompts(style, template_loader=_dummy_loader)[0][
        "prompt"
    ]
    assert "evaluate_model" in text
    assert "do NOT compute your own metrics" in text


@pytest.mark.unit
@pytest.mark.parametrize("style", sorted(PROMPT_STYLES))
def test_optimal_tool_calls_are_the_hpc_training_workflow(style: str) -> None:
    """The optimal sequence is the HPC training-code workflow, never the default.

    Regression guard for the gap Copilot's PR review flagged: without these
    fields, evaluate_agent.py scores tool usage against
    optimize/simulate/render.
    """
    prompts = create_training_code_prompts(style, template_loader=_dummy_loader)
    for p in prompts:
        names = [tc["name"] for tc in p["optimal_tool_calls"]]
        # The core HPC training-code workflow is always present, in order.
        assert "write_training_script" in names
        assert "submit_slurm_job" in names
        assert "monitor_job_until_complete" in names
        assert "evaluate_model" in names
        # The optimize/simulate/render default must NOT appear.
        assert "optimize_design" not in names
        assert "simulate_design" not in names
        assert "render_design" not in names
        # The scaffold embeds the blanked file inline for every tier, so no
        # tier's optimum includes a (redundant) load_template_skeleton fetch.
        # That tool re-enters when Week-3 switches T5 to tool-based delivery.
        assert "load_template_skeleton" not in names
        # metadata.expected_workflow_steps mirrors the tool-call names.
        assert p["metadata"]["expected_workflow_steps"] == names


@pytest.mark.unit
@pytest.mark.parametrize("tier", sorted(TIERS))
def test_verbose_contract_differs_from_terse(tier: str) -> None:
    """The verbose contract must carry more detail than the terse one."""
    terse = create_training_code_prompts(f"{tier}-terse", template_loader=_dummy_loader)
    verbose = create_training_code_prompts(
        f"{tier}-verbose", template_loader=_dummy_loader
    )
    # Same seed count, same embedded template, but different prompt text.
    assert len(terse) == len(verbose) == len(SEEDS)
    for t, v in zip(terse, verbose, strict=True):
        assert t["prompt"] != v["prompt"]
        # Verbose is the more detailed contract.
        assert len(v["prompt"]) > len(t["prompt"])


@pytest.mark.unit
def test_unknown_style_raises() -> None:
    with pytest.raises(ValueError, match="Unknown prompt style"):
        create_training_code_prompts("t9-terse", template_loader=_dummy_loader)


@pytest.mark.unit
@pytest.mark.parametrize("tier", sorted(TIERS))
def test_default_loader_blanks_from_source_of_truth(tier: str) -> None:
    """The real loader blanks the tier's regions from the tagged source.

    Replaces the old placeholder-loader test: the loader now derives the
    blanked template on the fly via the blanker, so each tier's regions become
    ``# BLANK <id>`` markers and no ``# REGION`` markers survive.
    """
    from benchmarks.problems.training_code_beams2d import blanker
    from benchmarks.problems.training_code_beams2d import generate_prompts as gp

    text = gp._load_blanked_template(tier)
    for region in TIERS[tier]["blanked_regions"]:
        assert f"# BLANK {region}" in text
    # No real REGION/END markers survive. (A substring check would false-match
    # the source-of-truth's module docstring, which mentions "# REGION" in
    # prose; parse_regions's strict per-line regex ignores that.)
    assert not blanker.parse_regions(text)
    assert text.count("<fill here>") == len(TIERS[tier]["blanked_regions"])


@pytest.mark.unit
def test_default_loader_preserves_contracts_in_every_tier() -> None:
    """Every tier keeps the cross-file contract anchors the validator checks."""
    from benchmarks.problems.training_code_beams2d import generate_prompts as gp

    for tier in TIERS:
        text = gp._load_blanked_template(tier)
        assert "class NetG(nn.Module):" in text
        assert "class NetD(nn.Module):" in text
        assert "Generator = NetG" in text
        assert '"generator": net_g.state_dict()' in text


@pytest.mark.unit
def test_missing_source_of_truth_raises_clear_error(tmp_path, monkeypatch) -> None:
    """A missing source-of-truth gives a what/where hint, not a bare error."""
    from benchmarks.problems.training_code_beams2d import generate_prompts as gp

    monkeypatch.setattr(gp, "SOURCE_OF_TRUTH", tmp_path / "does_not_exist.py")
    with pytest.raises(FileNotFoundError, match="source-of-truth not found"):
        gp._load_blanked_template("t2")


@pytest.mark.unit
def test_t4_default_prompt_keeps_signatures_blanks_bodies() -> None:
    """End-to-end: a real (non-injected) T4 prompt blanks bodies, keeps signatures."""
    prompts = create_training_code_prompts("t4-verbose")  # default loader
    embedded = prompts[0]["prompt"]
    assert "# BLANK B3.G.init" in embedded
    assert "# BLANK B3.G.forward" in embedded
    assert "def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:" in embedded
    assert "self.up_blocks = nn.Sequential(" not in embedded  # body gone
