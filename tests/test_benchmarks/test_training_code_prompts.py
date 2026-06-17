"""Tests for benchmarks/problems/training_code_beams2d/generate_prompts.py.

The prompt-assembly logic is exercised with an injected dummy template so most
tests don't read the source-of-truth from disk. They confirm the tier/verbosity
matrix, the output JSON schema, and that the terse vs verbose contracts differ.
A separate test exercises the real blanker-backed default loader.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.problems.training_code_beams2d.generate_prompts import (
    ALGORITHMS,
    DEFAULT_ALGORITHM,
    PROMPT_STYLES,
    SEEDS,
    VERBOSITIES,
    create_training_code_prompts,
)

# The default algorithm's tier->region map (also the canonical tier-key set,
# shared across algorithms). The per-algorithm maps are private
# (``_CGAN_CNN_TIERS`` / ``_DIFFUSION_TIERS``); reach the default via the registry.
TIERS = ALGORITHMS[DEFAULT_ALGORITHM]["tiers"]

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
        # That tool would re-enter only if T5 switched to tool-based delivery.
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

    monkeypatch.setattr(
        gp, "_source_of_truth", lambda _algorithm: tmp_path / "does_not_exist.py"
    )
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


# --- multi-algorithm: diffusion_2d_cond -------------------------------------


@pytest.mark.unit
def test_registry_default_is_cgan_and_has_diffusion() -> None:
    assert DEFAULT_ALGORITHM == "cgan_cnn_2d"
    assert set(ALGORITHMS) == {"cgan_cnn_2d", "diffusion_2d_cond"}
    # Both algorithms expose the same tier keys, so the style set is shared.
    for spec in ALGORITHMS.values():
        assert set(spec["tiers"]) == set(TIERS)


@pytest.mark.unit
@pytest.mark.parametrize("style", sorted(PROMPT_STYLES))
def test_diffusion_prompts_generate(style: str) -> None:
    """The diffusion algorithm produces prompts from its own template + config
    (real on-disk loader), with diffusion content and no leaked cGAN hints."""
    prompts = create_training_code_prompts(style, algorithm="diffusion_2d_cond")
    assert len(prompts) == len(SEEDS)
    tier = style.rsplit("-", 1)[0]
    expected_regions = ALGORITHMS["diffusion_2d_cond"]["tiers"][tier]["blanked_regions"]
    for p in prompts:
        assert p["conditions"]["algorithm"] == "diffusion_2d_cond"
        assert p["metadata"]["blanked_regions"] == expected_regions
        assert "NoiseProcess" in p["prompt"]  # diffusion class present/referenced
        assert "Generator = NetG" not in p["prompt"]  # cGAN hint must not leak
        assert "evaluate_model" in p["prompt"]


@pytest.mark.unit
def test_diffusion_t4_blanks_the_noiseprocess_class() -> None:
    """T4 (architecture) for diffusion blanks B3 = the NoiseProcess class body,
    keeping the class line."""
    embedded = create_training_code_prompts("t4-terse", algorithm="diffusion_2d_cond")[
        0
    ]["prompt"]
    assert "# BLANK B3" in embedded
    assert "class NoiseProcess:" in embedded


@pytest.mark.unit
def test_unknown_algorithm_raises() -> None:
    with pytest.raises(ValueError, match="Unknown algorithm"):
        create_training_code_prompts("t2-terse", algorithm="nonexistent_algo")


@pytest.mark.unit
@pytest.mark.parametrize("style", sorted(PROMPT_STYLES))
def test_diffusion_prompt_threads_algorithm_through_tools(style: str) -> None:
    """The diffusion prompt must tell the agent to pass ``diffusion_2d_cond`` to
    the workflow tools, whose params all default to cGAN. Without this a forgotten
    param silently routes the trial through the cGAN tools/artifact."""
    text = create_training_code_prompts(style, algorithm="diffusion_2d_cond")[0][
        "prompt"
    ]
    assert 'filename="diffusion_2d_cond_candidate.py"' in text
    assert 'algorithm_id="diffusion_2d_cond"' in text  # validate_training_script
    assert 'algorithm="diffusion_2d_cond"' in text  # evaluate_model


@pytest.mark.unit
@pytest.mark.parametrize("style", sorted(PROMPT_STYLES))
def test_cgan_prompt_has_no_tool_wiring_block(style: str) -> None:
    """cGAN is every tool's default, so its prompt carries no wiring instruction
    -- the ``tool_wiring`` field is additive and cGAN's is empty, keeping the
    historical cGAN prompt text unchanged."""
    text = create_training_code_prompts(style, template_loader=_dummy_loader)[0][
        "prompt"
    ]
    assert "MUST thread the algorithm" not in text
    assert "algorithm_id=" not in text


@pytest.mark.unit
def test_cli_accepts_ignored_seed_and_samples_flags() -> None:
    """generate_prompts.py accepts --seed/--samples (ignored) for CLI parity with
    the sibling fixed-prompt problems (hpc_train_beams2d, rag_beams2d), so a
    uniform prompt-generation script can pass them to any problem without error."""
    script = (
        Path(__file__).resolve().parents[2]
        / "benchmarks"
        / "problems"
        / "training_code_beams2d"
        / "generate_prompts.py"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--style",
            "t2-terse",
            "--seed",
            "7",
            "--samples",
            "3",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    # The flags are inert -- output is the full fixed prompt set regardless.
    assert "unrecognized arguments" not in result.stderr
