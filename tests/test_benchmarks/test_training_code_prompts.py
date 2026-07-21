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

# Styles every algorithm supports: the canonical tiers plus the functional
# ``*-func`` tiers, which both cgan and diffusion define. The spec-only
# ``t6``/``t6v2`` open-synthesis styles remain cgan-only (excluded here).
_SHARED_STYLES = sorted(
    s
    for s, cfg in PROMPT_STYLES.items()
    if cfg["tier"] in ALGORITHMS["diffusion_2d_cond"]["tiers"]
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
        # Embedded template is present for tiers that have one; spec-only tiers (t6)
        # deliver an interface spec instead, so no template is embedded.
        if not style.startswith("t6"):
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
def test_undefined_tier_for_algorithm_raises() -> None:
    # The style set is cgan's superset; the ``*-func`` tiers are not (yet)
    # defined for diffusion, so requesting one must raise a clear ValueError
    # rather than a raw KeyError on ``spec["tiers"][tier]``.
    assert "t4-func" not in ALGORITHMS["diffusion_2d_cond"]["tiers"]
    with pytest.raises(ValueError, match="has no tier 't4-func'"):
        create_training_code_prompts(
            "t4-func-terse",
            algorithm="diffusion_2d_cond",
            template_loader=_dummy_loader,
        )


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
    # The canonical tiers AND the functional ``*-func`` tiers are shared across
    # both algorithms; the spec-only ``t6``/``t6v2`` open-synthesis tiers are
    # cgan-only.
    canonical = {"t2", "t3", "t4", "t5"}
    for spec in ALGORITHMS.values():
        assert canonical <= set(spec["tiers"])
    for algo in ("cgan_cnn_2d", "diffusion_2d_cond"):
        assert {"t4-func", "t5-func"} <= set(ALGORITHMS[algo]["tiers"])
    assert set(ALGORITHMS["diffusion_2d_cond"]["tiers"]) == canonical | {
        "t4-func",
        "t5-func",
    }
    assert {"t6", "t6v2"} & set(ALGORITHMS["diffusion_2d_cond"]["tiers"]) == set()


@pytest.mark.unit
@pytest.mark.parametrize("algorithm", sorted(ALGORITHMS))
def test_every_tier_has_terse_and_verbose_contract(algorithm: str) -> None:
    """Each tier in an algorithm's map must have BOTH a terse and a verbose
    contract, so a future tier added without a contract fails here rather than
    with a raw KeyError at prompt-build time."""
    spec = ALGORITHMS[algorithm]
    tiers = set(spec["tiers"])
    missing_terse = tiers - set(spec["contracts_terse"])
    missing_verbose = tiers - set(spec["contracts_verbose"])
    assert not missing_terse, (
        f"{algorithm}: tiers missing a terse contract: {sorted(missing_terse)}"
    )
    assert not missing_verbose, (
        f"{algorithm}: tiers missing a verbose contract: {sorted(missing_verbose)}"
    )


@pytest.mark.unit
@pytest.mark.parametrize("style", _SHARED_STYLES)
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
@pytest.mark.parametrize("style", _SHARED_STYLES)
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


@pytest.mark.unit
def test_cli_undefined_tier_exits_cleanly() -> None:
    """The CLI must exit with an actionable message -- not a raw KeyError
    traceback -- when a tier the algorithm doesn't define is requested (the
    ``main()`` banner reads ``spec["tiers"][tier]`` before the guarded
    library call, so it needs its own pre-check)."""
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
            "--algorithm",
            "diffusion_2d_cond",
            "--style",
            "t4-func-terse",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode != 0
    assert "has no tier 't4-func'" in result.stderr
    # The whole point of the guard: a clean exit, not a raw KeyError traceback.
    assert "Traceback" not in result.stderr


# --- functional tiers (t4-func / t5-func) -----------------------------------


@pytest.mark.unit
def test_functional_styles_are_registered() -> None:
    """The functional tiers add four styles to the matrix, defined by BOTH algorithms."""
    func_styles = (
        "t4-func-terse",
        "t4-func-verbose",
        "t5-func-terse",
        "t5-func-verbose",
    )
    for style in func_styles:
        assert style in PROMPT_STYLES
    # ...and they ARE in the shared subset now (both cgan + diffusion define them).
    assert all(s in _SHARED_STYLES for s in func_styles)


@pytest.mark.unit
@pytest.mark.parametrize(
    "style",
    ["t4-func-terse", "t4-func-verbose", "t5-func-terse", "t5-func-verbose"],
)
def test_functional_prompt_blanks_sampler_and_wires_functional_eval(style: str) -> None:
    """A real (on-disk) func prompt blanks B9.sample and wires the functional
    validation + eval (require_sample + eval_mode='functional' + candidate_path)."""
    p = create_training_code_prompts(style)[0]  # default (real) loader
    text = p["prompt"]
    assert "B9.sample" in p["metadata"]["blanked_regions"]
    assert "# BLANK B9.sample" in text
    assert "require_sample=True" in text
    assert "eval_mode='functional'" in text
    assert "candidate_path=" in text
    # The reference sampler body must be gone (the agent writes it).
    assert "return th.clamp(gen, 1e-3, 1.0)" not in text
    # Still requires the evaluate_model tool + forbids DIY metrics.
    assert "evaluate_model" in text
    assert "do NOT compute your own metrics" in text


@pytest.mark.unit
@pytest.mark.parametrize(
    "style",
    ["t4-func-terse", "t4-func-verbose", "t5-func-terse", "t5-func-verbose"],
)
def test_diffusion_functional_prompt_blanks_sampler_and_wires_eval(style: str) -> None:
    """A diffusion func prompt blanks B9.sample, wires the functional validation +
    eval, and drops the reference diffusion sampler body for the agent to author."""
    p = create_training_code_prompts(style, algorithm="diffusion_2d_cond")[0]
    text = p["prompt"]
    assert "B9.sample" in p["metadata"]["blanked_regions"]
    assert "# BLANK B9.sample" in text
    assert "require_sample=True" in text
    assert "eval_mode='functional'" in text
    assert "evaluate_model" in text
    # The reference diffusion sampler body must be gone (the agent writes it).
    assert "return th.clamp(designs, 1e-3, 1.0)" not in text
    # No cGAN hints leaked into the diffusion prompt.
    assert "Generator = NetG" not in text


@pytest.mark.unit
@pytest.mark.parametrize("style", ["t4-terse", "t4-verbose", "t5-terse", "t5-verbose"])
def test_canonical_prompt_has_no_sampler_or_functional_wiring(style: str) -> None:
    """Canonical tiers strip B9.sample entirely -- no sampler, no functional eval
    wiring -- so the canonical-grid prompts are unaffected by the new region."""
    text = create_training_code_prompts(style)[0]["prompt"]  # real loader
    assert "B9.sample" not in text
    assert "def sample(" not in text
    assert "eval_mode='functional'" not in text
    assert "require_sample=True" not in text


@pytest.mark.unit
def test_diffusion_spec_only_style_raises_clear_error() -> None:
    """A spec-only style (t6/t6v2, still cgan-only) against diffusion fails clearly.

    Diffusion now defines the functional ``*-func`` tiers, but not the spec-only
    open-synthesis tiers -- requesting one must raise the clean tier guard.
    """
    with pytest.raises(ValueError, match="has no tier 't6'"):
        create_training_code_prompts("t6-terse", algorithm="diffusion_2d_cond")


# --- T6 open synthesis (spec-only) ------------------------------------------


@pytest.mark.unit
def test_t6_styles_registered() -> None:
    """T6 adds two cgan-only spec-only styles; not in the diffusion-shared subset."""
    for style in ("t6-terse", "t6-verbose"):
        assert style in PROMPT_STYLES
    assert not any(s.startswith("t6") for s in _SHARED_STYLES)


@pytest.mark.unit
def test_t6_is_a_functional_tier() -> None:
    from benchmarks.problems.training_code_beams2d import generate_prompts as gp

    assert gp._is_functional_tier("t6") is True
    assert gp._is_spec_only_tier("t6") is True
    assert gp._is_spec_only_tier("t4-func") is False


@pytest.mark.unit
@pytest.mark.parametrize("style", ["t6-terse", "t6-verbose"])
def test_t6_prompt_is_spec_only_and_wires_functional_eval(style: str) -> None:
    """A real (on-disk) T6 prompt delivers the interface spec (no template) and
    wires the functional validation + eval."""
    p = create_training_code_prompts(style)[0]  # default (real) loader
    text = p["prompt"]
    # Open-synthesis framing + interface spec present.
    assert "NOVEL" in text
    assert "Do NOT reproduce" in text
    assert "Generator(nn.Module)" in text
    assert "sample(model" in text
    assert 'f"{args.problem_id}_{args.algo}_generator"' in text  # artifact convention
    # Eval preconditions the agent can't infer from the reference: latent_dim must
    # be in the wandb run config (functional_eval reads run.config["latent_dim"]),
    # and everything sample() needs must live in the single checkpointed Generator.
    assert "wandb run config" in text
    assert "single `Generator`" in text
    # Functional eval wiring.
    assert "require_sample=True" in text
    assert "eval_mode='functional'" in text
    assert "candidate_path=" in text
    assert "evaluate_model" in text
    assert "do NOT compute your own metrics" in text
    # NOT a fill-the-blanks template: no blanked reference is embedded.
    assert "partially-blanked" not in text
    assert "# BLANK" not in text
    # The provided I/O harness IS included (so the agent doesn't reverse-engineer
    # the EngiBench dataset API), but the agent authors the algorithm itself.
    assert "BUILTIN_PROBLEMS" in text
    assert "problem.dataset" in text
    assert "YOUR NOVEL ALGORITHM" in text
    # The Generator/sample() placeholder is at MODULE scope (the eval imports
    # Generator by name), and the harness ends cleanly (wandb.finish()).
    assert "MODULE SCOPE" in text
    assert "wandb.finish()" in text
    # No REFERENCE ALGORITHM leaks -- only the I/O plumbing is provided, never the
    # cGAN body (these identifiers are cGAN-implementation-only).
    assert "ConvTranspose2d" not in text
    assert "crit_adv" not in text
    # Run identity: an agent-owned algo_label names the wandb run + is logged to
    # config (with tier), so the novel model isn't stored under the canonical family
    # id. The label does NOT touch the artifact name -- that stays keyed on --algo.
    assert "algo_label" in text  # the Args field
    assert "`algo_label` default in Args" in text  # instruction: set the default...
    assert "does not pass it" in text  # ...because the runner supplies no CLI flag
    assert "args.algo_label" in text  # the run name uses it
    # Run name follows engiopt's convention {problem}__{algo}__{seed}__{ts} -- a
    # BARE seed number (like the canonical cgan runs), not a "seedN" prefix.
    assert "{args.problem_id}__{args.algo_label}__{args.seed}__" in text
    assert "seed{args.seed}" not in text
    assert '"tier": "t6"' in text  # tier logged to config
    # The run NAME no longer embeds the bare family id (__{args.algo}__ was the old
    # misleading name); the artifact name still uses _{args.algo}_generator.
    assert "__{args.algo}__" not in text
    assert 'f"{args.problem_id}_{args.algo}_generator"' in text
    # Design visualisation: a harness-provided, algorithm-agnostic grid logger drives
    # the agent's sample() and logs to the wandb "designs" panel. It reproduces
    # engiopt's EXACT view -- a 5x5 grid of 25 designs, each subplot titled with its
    # condition key:value pairs -- fired once post-training + a progression hook.
    assert "def log_design_grid(" in text  # the provided helper
    assert "wandb.Image(" in text  # it logs an image to wandb
    assert '"designs"' in text  # the media panel key (matches engiopt)
    assert "log_design_grid(generator" in text  # harness calls it after training
    assert "`log_design_grid(...)` helper" in text  # the contract mentions it
    # Exact-engiopt-view invariants (must match templates/*/*.py's B7 logging):
    assert "subplots(5, 5, figsize=(12, 12))" in text  # 25-design 5x5 grid, 12x12
    assert "title.set_text(" in text  # per-subplot condition-value titles
    assert "conditions_keys" in text  # title names + the harness call pass them
    assert "sample_interval" in text  # the progression cadence (Args + guidance)
    # The grid logger no-ops under the offline dryrun (WANDB_MODE=offline) so the
    # per-batch --sample-interval 1 render can't make the CPU dryrun crawl.
    assert 'os.environ.get("WANDB_MODE"' in text
    # It ALWAYS logs under the single "designs" key (no `tag` param to override) so
    # wandb renders ONE panel with a step slider -- not many per-step panels.
    assert 'wandb.log({"designs": wandb.Image(' in text
    assert "SLIDER" in text or "slider" in text  # guidance explains the mechanism
    assert "per-step keys" in text  # guidance warns against fragmenting the panel
    # Metadata: empty blanked_regions.
    assert p["metadata"]["blanked_regions"] == []


# --- T6 v2 open synthesis, agent-declared interface (spec-only) --------------


@pytest.mark.unit
def test_t6v2_styles_registered() -> None:
    """T6 v2 adds two cgan-only spec-only styles; not in the diffusion-shared subset."""
    for style in ("t6v2-terse", "t6v2-verbose"):
        assert style in PROMPT_STYLES
    assert not any(s.startswith("t6v2") for s in _SHARED_STYLES)


@pytest.mark.unit
def test_t6v2_is_a_functional_and_spec_only_tier() -> None:
    from benchmarks.problems.training_code_beams2d import generate_prompts as gp

    assert gp._is_functional_tier("t6v2") is True
    assert gp._is_spec_only_tier("t6v2") is True


@pytest.mark.unit
@pytest.mark.parametrize("style", ["t6v2-terse", "t6v2-verbose"])
def test_t6v2_prompt_declares_own_interface(style: str) -> None:
    """A real T6 v2 prompt tells the agent to DECLARE its own interface (a top-level
    CONTRACT) instead of conforming to the fixed cGAN I/O -- and wires functional eval."""
    from benchmarks.problems.training_code_beams2d.generate_prompts import (
        _BINDABLE_SAMPLE_ARGS,
        _CONDITIONING_LAYOUTS,
    )

    p = create_training_code_prompts(style)[0]  # default (real) loader
    text = p["prompt"]
    # Open-synthesis framing + the agent-declared CONTRACT (the whole point of v2).
    assert "NOVEL" in text
    assert "CONTRACT = {" in text  # the declaration the eval reads
    for field in (
        "model_class",
        "conditioning_layout",
        "checkpoint_filename",
        "checkpoint_key",
        "artifact_suffix",
        "sample_args",
    ):
        assert field in text, f"CONTRACT field {field!r} not documented"
    # The standardized constructor + the harness-provided vocab (sourced from the real
    # schema, so the prompt can't drift from what the eval/validate adapters accept).
    assert "(latent_dim, n_conds, design_shape)" in text
    assert _BINDABLE_SAMPLE_ARGS in text  # sample_args must be drawn from this set
    assert _CONDITIONING_LAYOUTS in text  # conditioning_layout must be one of these
    # Checkpoint/artifact use STRING LITERALS matching CONTRACT (the static validator's
    # source scan needs literals), NOT the fixed cGAN generator convention and NOT
    # CONTRACT[...] subscripts (which the scan can't resolve -> would fail validate).
    assert 'th.save({"model": model.state_dict()}, "model.pth")' in text
    assert 'wandb.Artifact(f"{args.problem_id}_{args.algo}_model"' in text
    assert "STRING LITERALS" in text  # the spec warns they must match CONTRACT
    assert "generator.pth" not in text  # v1's fixed checkpoint must NOT be forced
    assert 'f"{args.problem_id}_{args.algo}_generator"' not in text  # nor its artifact
    # Functional eval wiring (same as every functional tier).
    assert "require_sample=True" in text
    assert "eval_mode='functional'" in text
    assert "candidate_path=" in text
    assert "do NOT compute your own metrics" in text
    # Spec-only: no blanked reference template embedded.
    assert "partially-blanked" not in text
    assert "# BLANK" not in text
    # The provided I/O harness IS included (dataset API), tier logged to config.
    assert "BUILTIN_PROBLEMS" in text
    assert '"tier": "t6v2"' in text
    assert p["metadata"]["blanked_regions"] == []


@pytest.mark.unit
def test_t6v2_boilerplate_is_valid_python_with_parseable_contract() -> None:
    """The embedded T6 v2 boilerplate the agent starts from is valid Python, and its
    placeholder CONTRACT parses through the REAL parser + is eval-valid (all sample_args
    bindable, a known conditioning layout) -- so the agent begins from a working shape."""
    import ast

    from benchmarks.problems.training_code_beams2d.generate_prompts import (
        _T6V2_BOILERPLATE,
    )
    from benchmarks.shared.agent_contract import (
        CONDITIONING_LAYOUTS,
        SAMPLE_BINDINGS,
        parse_agent_contract,
    )

    ast.parse(_T6V2_BOILERPLATE)  # compiles
    c = parse_agent_contract(_T6V2_BOILERPLATE)  # the real static parser accepts it
    assert set(c.sample_args) <= SAMPLE_BINDINGS
    assert c.conditioning_layout in CONDITIONING_LAYOUTS
    assert c.latent_dim is not None and c.latent_dim > 0
    # The checkpoint/artifact use STRING LITERALS that MATCH the placeholder CONTRACT
    # (checkpoint_key / checkpoint_filename / artifact_suffix), so a candidate keeping
    # the boilerplate verbatim passes check_checkpoint + check_artifact_name -- the
    # static scans need literals, not CONTRACT[...] subscripts. (A full validate of such
    # a candidate is covered by test_training_code_gen.py's v2 tests.)
    assert (
        f'th.save({{"{c.checkpoint_key}": model.state_dict()}}, "{c.checkpoint_filename}")'
        in _T6V2_BOILERPLATE
    )
    assert f'_{c.artifact_suffix}"' in _T6V2_BOILERPLATE  # literal artifact suffix
    # Precise guard against the subscript-key regression (the bug this fixed): the
    # th.save() key + artifact suffix must NOT be CONTRACT[...] subscripts in the CODE.
    assert "th.save({CONTRACT[" not in _T6V2_BOILERPLATE
    assert "_{CONTRACT[" not in _T6V2_BOILERPLATE


@pytest.mark.unit
def test_t6_boilerplates_share_identical_plumbing() -> None:
    """The t6 and t6v2 boilerplates duplicate the STABLE shared plumbing (import
    header, seeding, EngiBench dataset load). They are kept as independent, self-
    contained templates on purpose, so guard against SILENT drift: those blocks must
    stay byte-identical between the two (they intentionally diverge only in the
    CONTRACT / checkpoint / conditioning parts)."""
    from benchmarks.problems.training_code_beams2d.generate_prompts import (
        _T6_BOILERPLATE,
        _T6V2_BOILERPLATE,
    )

    def _block(bp: str, start: str, end: str) -> str:
        lines = bp.splitlines()
        i = next(k for k, ln in enumerate(lines) if start in ln)
        j = next(k for k, ln in enumerate(lines) if end in ln)
        return "\n".join(lines[i : j + 1])

    # import header (everything before the Args dataclass)
    assert (
        _T6_BOILERPLATE.split("@dataclasses.dataclass")[0]
        == _T6V2_BOILERPLATE.split("@dataclasses.dataclass")[0]
    )
    # seeding block
    assert _block(
        _T6_BOILERPLATE, "th.manual_seed(args.seed)", "device = th.device("
    ) == _block(_T6V2_BOILERPLATE, "th.manual_seed(args.seed)", "device = th.device(")
    # EngiBench dataset load (the API agents are known to hallucinate)
    assert _block(_T6_BOILERPLATE, "Training data:", "DataLoader(ds") == _block(
        _T6V2_BOILERPLATE, "Training data:", "DataLoader(ds"
    )
