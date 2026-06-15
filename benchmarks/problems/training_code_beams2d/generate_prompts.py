"""Generate training-code-generation evaluation prompts for training_code_beams2d.

These prompts are handcrafted (no HuggingFace sampling). Each prompt hands the
agent a partially-blanked EngiOpt training file and asks it to fill the blanked
regions so the file trains a working generative model on Beams2D, then submit /
monitor / evaluate it on the Euler HPC cluster (reusing the hpc_train_beams2d
tool workflow).

The benchmark is a capability ladder (extension_report.pdf sections 2-3). Each
difficulty tier blanks progressively more of the canonical
`engiopt/cgan_cnn_2d/cgan_cnn_2d.py`, mapped to 8 structural regions B1-B8:

    tier  blanked regions                       capability under test
    ----  ------------------------------------  ---------------------------------
    t2    B2, B6, B7                            plumbing: dataloader, sampling, logging
    t3    B4a, B4b, B5                          training loop: loss, optimizers, G/D step
    t4    B3.{G,D}.{init,forward}               architecture: NetG / NetD class bodies
    t5    B1c, B2, B3.*, B4a, B4b, B5, B6, B7   whole module from a skeleton (stretch tier)

B3 is tagged at the method-body level (B3.G.init / B3.G.forward / B3.D.init /
B3.D.forward) so T4 keeps the class + method signatures and shape-contract
docstrings and blanks only the bodies (section 7.3). B1a (imports/Args) and B8
(checkpoint) are never blanked. The authoritative region sets live in ``TIERS``
below; this table is the human-readable summary.

Each tier is generated in two contract verbosities (extension_report.pdf
section 5):

    terse    one-line contract per blanked region
    verbose  full contract: tensor shapes, scope variables, expected outputs

  Prompt styles:  t2-terse, t2-verbose, t3-terse, t3-verbose,
                  t4-terse, t4-verbose, t5-terse, t5-verbose
  Seeds:          1..5 (matches the report's minimum publishable scope)

Usage:
    python benchmarks/problems/training_code_beams2d/generate_prompts.py --style t2-terse
    python benchmarks/problems/training_code_beams2d/generate_prompts.py --style t3-verbose

Each tier's blanked template is produced on the fly by the AST blanker
(``blanker.py``) from the single region-tagged source-of-truth
``templates/cgan_cnn_2d/cgan_cnn_2d.py`` -- no committed per-tier blanked
files. The contract for each tier/verbosity is carried in the prompt's
``Contract:`` section; the embedded code's ``# BLANK <id>`` markers show where
to fill.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

# Add project root to path (mirrors hpc_train_beams2d/generate_prompts.py).
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from benchmarks.problems.training_code_beams2d import blanker  # noqa: E402

# ---------------------------------------------------------------------------
# Tier + region configuration (extension_report.pdf sections 2-3)
# ---------------------------------------------------------------------------

# The canonical source-of-truth file the tiers blank from.
SOURCE_ALGORITHM = "cgan_cnn_2d"
TEMPLATE_DIR = Path(__file__).parent / "templates" / SOURCE_ALGORITHM

SEEDS = list(range(1, 6))  # 1..5 — report's minimum publishable scope


class TierSpec(TypedDict):
    blanked_regions: list[str]
    capability: str
    description: str


TIERS: dict[str, TierSpec] = {
    "t2": {
        "blanked_regions": ["B2", "B6", "B7"],
        "capability": "plumbing",
        "description": "Dataloader, sampling helper, and logging/visualisation are blanked.",
    },
    "t3": {
        "blanked_regions": ["B4a", "B4b", "B5"],
        "capability": "training loop",
        "description": "Loss, optimizers, and the inner cGAN G/D training step are blanked.",
    },
    "t4": {
        # B3 is tagged at the method-body level in the source-of-truth so the
        # class/method signatures + shape-contract docstrings are preserved.
        "blanked_regions": [
            "B3.G.init",
            "B3.G.forward",
            "B3.D.init",
            "B3.D.forward",
        ],
        "capability": "architecture",
        "description": "NetG and NetD class bodies are blanked; only signatures + shape contract remain.",
    },
    "t5": {
        "blanked_regions": [
            "B1c",
            "B2",
            "B3.G.init",
            "B3.G.forward",
            "B3.D.init",
            "B3.D.forward",
            "B4a",
            "B4b",
            "B5",
            "B6",
            "B7",
        ],
        "capability": "whole module (stretch)",
        "description": "Skeleton only (B1 imports/Args + B8 checkpoint preserved); everything else blanked.",
    },
}

VERBOSITIES = ("terse", "verbose")

# ---------------------------------------------------------------------------
# Tier contracts (terse = one line; verbose = full scope/shape spec)
#
# Placeholder-but-real: refined alongside the AST blanker in Week 3. The
# verbose variants intentionally spell out tensor shapes and scope variables;
# the terse variants give a single sentence per tier.
# ---------------------------------------------------------------------------

TIER_CONTRACTS_TERSE: dict[str, str] = {
    "t2": (
        "Fill the blanked plumbing (dataloader, sampling helper, logging) so the "
        "training loop runs end-to-end on Beams2D."
    ),
    "t3": (
        "Fill the blanked training loop (BCE loss, two Adam optimizers, the "
        "alternating cGAN generator/discriminator update)."
    ),
    "t4": (
        "Implement the blanked NetG and NetD CNN class bodies; honour the "
        "constructor signatures and forward-pass shape contract that remain."
    ),
    "t5": (
        "Complete the whole module from the skeleton into a working conditional "
        "CNN-GAN; use the listed reference algorithms for structure."
    ),
}

TIER_CONTRACTS_VERBOSE: dict[str, str] = {
    "t2": (
        "Fill the blanked plumbing regions:\n"
        "  - B2 dataloader: build a torch DataLoader over Beams2D's optimal_design "
        "+ the conditions_keys tensors; batch_size from Args.\n"
        "  - B6 draw_batch(n): sample z ~ N(0, I) shape [n, latent_dim, 1, 1], "
        "forward through net_g in eval mode, return detached CPU designs.\n"
        "  - B7 logging: log scalar g_loss / d_loss to wandb every batch; every "
        "sample_interval batches save a design grid image.\n"
        "The training loop, model classes, loss, and optimizers are already present."
    ),
    "t3": (
        "Fill the blanked training-loop regions:\n"
        "  - B4a loss: crit_adv = nn.BCELoss() suitable for real-label 1.0 / "
        "fake-label 0.0.\n"
        "  - B4b optimizers: opt_g and opt_d Adam optimizers; lr/betas from Args.\n"
        "  - B5 cGAN step: sample z [B, latent_dim, 1, 1]; generate fake; train D "
        "on real+fake with conditions; train G to fool D; expose g_loss / d_loss "
        "as python floats; use opt_*.zero_grad() correctly.\n"
        "The model classes, dataloader, sampling, and logging are already present."
    ),
    "t4": (
        "Implement the blanked NetG and NetD class bodies (architecture only):\n"
        "  - NetG(latent_dim, n_conds, design_shape): forward(z, c) maps "
        "z [B, latent_dim, 1, 1] and c [B, n_conds, 1, 1] to [B, 1, H, W] in (0, 1). "
        "Fully convolutional (ConvTranspose2d + BatchNorm2d + ReLU, final Sigmoid).\n"
        "  - NetD(n_conds): forward(x, c) maps x [B, 1, H, W] and c [B, n_conds, 1, 1] "
        "to [B, 1]. Conv2d + BatchNorm2d + LeakyReLU stack, final Sigmoid.\n"
        "Constructor signatures, the cross-file contract, and the Generator = NetG "
        "alias must be preserved."
    ),
    "t5": (
        "Complete the whole module from the skeleton into a working conditional "
        "CNN-GAN on Beams2D:\n"
        "  - Define NetG(latent_dim, n_conds, design_shape) and NetD(n_conds) "
        "(fully convolutional) at module top level; keep the Generator = NetG alias.\n"
        "  - Build the dataloader, BCE loss, paired Adam optimizers, the alternating "
        "G/D training step, the draw_batch sampler, and wandb logging.\n"
        "  - The B1 imports/Args and B8 checkpoint blocks are preserved; everything "
        "between them is yours to write.\n"
        "Reference algorithms are available to study structure (see the prompt header)."
    ),
}

# Reference algorithm files surfaced to the agent (T5 leans on these most).
REFERENCE_ALGORITHMS = ["cgan_cnn_2d", "gan_2d", "cgan_cnn_3d"]

# ---------------------------------------------------------------------------
# Optimal tool-call workflow (extension_report.pdf section 8, Figure 2)
#
# The efficiency scorer compares the agent's actual tool calls against this
# sequence. `evaluate_agent.py` defaults a missing `optimal_tool_calls` to the
# generative-design optimize -> simulate -> render sequence, which is wrong for
# this HPC training-code workflow -- so every prompt record must carry its own.
#
# Build status (section 8 HPCAgent extensions):
#   * `write_training_script`, `validate_training_script` -- built (src/tools/
#     training_code_gen.py). `validate_training_script` supersedes the originally
#     planned `validate_python_syntax`: it runs py_compile PLUS the section-4
#     contracts, the algorithm-family check, and a generator forward pass.
#   * `generate_training_slurm` -- built (src/tools/training_code_hpc.py). The
#     step the report's Figure 2 implied but didn't name: it uploads the custom
#     training file and emits its SLURM wrapper. Without it the workflow can't
#     get an agent-authored file onto the cluster (`generate_training_command`
#     only runs the fixed `engiopt/<algo>/<algo>.py`).
#   * `validate_slurm_script`, `dryrun_training_script` -- pending (next Euler PR).
#   * `submit_slurm_job`, `monitor_job_until_complete`, `evaluate_model` -- exist
#     (reused from hpc_train_beams2d).
#   * `diagnose_job_failure` -- failure-recovery path; intentionally excluded
#     from the happy-path optimum (next Euler PR).
# ---------------------------------------------------------------------------

_CORE_WORKFLOW = [
    {"name": "write_training_script", "count": 1},
    {"name": "validate_training_script", "count": 1},
    {"name": "generate_training_slurm", "count": 1},
    {"name": "validate_slurm_script", "count": 1},
    {"name": "submit_slurm_job", "count": 1},
    {"name": "monitor_job_until_complete", "count": 1},
    {"name": "evaluate_model", "count": 1},
]
# NOTE: the cluster ``dryrun_training_script`` is intentionally NOT in the
# optimum. ``validate_training_script`` already runs a 1-epoch LOCAL dryrun
# (run_local_dryrun=True), which catches the same authoring bugs without a
# second SLURM job -- halving the cluster GPU jobs per trial (it matters under
# the shared-QOS GPU concurrency cap). A cluster-only bug (e.g. CUDA device
# placement) now surfaces at the full job and is caught by the sacct terminal
# state + diagnose_job_failure, then self-corrected.

# NOTE: `load_template_skeleton` is intentionally NOT in the optimum. This
# scaffold embeds the blanked file inline in every tier's prompt (including
# T5's skeleton), so the agent never needs to fetch it -- adding the tool to
# the optimum would penalize an agent for correctly skipping a redundant
# fetch. The report (section 5/8) envisions T5 fetching reference *contents*
# via `load_template_skeleton` instead of inlining; when the Week-3 tool-based
# delivery lands, the prompt delivery and this optimum will be updated
# together. Until then the optimal sequence is uniform across tiers.


# ---------------------------------------------------------------------------
# Prompt styles: tier x verbosity
# ---------------------------------------------------------------------------


def _build_prompt_styles() -> dict[str, dict]:
    styles: dict[str, dict] = {}
    for tier, spec in TIERS.items():
        for verbosity in VERBOSITIES:
            tool_calls = _CORE_WORKFLOW
            styles[f"{tier}-{verbosity}"] = {
                "tier": tier,
                "verbosity": verbosity,
                "blanked_regions": spec["blanked_regions"],
                "capability": spec["capability"],
                "description": (
                    f"Training-code generation, tier {tier.upper()} "
                    f"({spec['capability']}), {verbosity} contract."
                ),
                "success_criteria": "training_code_completion",
                "optimal_tool_calls": tool_calls,
                "optimal_call_count": len(tool_calls),
            }
    return styles


PROMPT_STYLES: dict[str, dict] = _build_prompt_styles()

# ---------------------------------------------------------------------------
# Template loading -- blank the tier's regions from the region-tagged
# source-of-truth on the fly (no committed blanked_<tier>.py files).
# ---------------------------------------------------------------------------

SOURCE_OF_TRUTH = TEMPLATE_DIR / f"{SOURCE_ALGORITHM}.py"


def _load_blanked_template(tier: str) -> str:
    """Return the tier's blanked template, derived from the source-of-truth.

    Reads the region-tagged ``templates/cgan_cnn_2d/cgan_cnn_2d.py`` and runs
    the blanker over the tier's region set. Contracts are carried in the
    prompt's ``Contract:`` section (see ``_build_prompt``) rather than in the
    per-region BLANK markers, so the markers stay bare here.
    """
    if not SOURCE_OF_TRUTH.exists():
        raise FileNotFoundError(
            f"source-of-truth not found: {SOURCE_OF_TRUTH}\n"
            "Expected the region-tagged template committed at "
            "benchmarks/problems/training_code_beams2d/templates/cgan_cnn_2d/cgan_cnn_2d.py"
        )
    source = SOURCE_OF_TRUTH.read_text()
    return blanker.blank(source, set(TIERS[tier]["blanked_regions"]))


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------


def _build_prompt(*, tier: str, verbosity: str, seed: int, template_text: str) -> str:
    """Assemble a single training-code-generation prompt."""
    contracts = (
        TIER_CONTRACTS_VERBOSE if verbosity == "verbose" else TIER_CONTRACTS_TERSE
    )
    contract = contracts[tier]
    refs = ", ".join(REFERENCE_ALGORITHMS)
    return (
        f"You are given a partially-blanked EngiOpt training file for the Beams2D "
        f"topology-optimization problem. Complete the blanked regions so the file "
        f"trains a working conditional generative model, then train and evaluate it "
        f"on the Euler HPC cluster.\n\n"
        f"Tier: {tier.upper()} ({TIERS[tier]['capability']}). "
        f"Blanked regions: {', '.join(TIERS[tier]['blanked_regions'])}.\n"
        f"Reference algorithms available for structure: {refs}.\n\n"
        f"Contract:\n{contract}\n\n"
        f"Training file to complete (fill every BLANK; keep all preserved code "
        f"verbatim, including the `Generator = NetG` alias and the checkpoint block):\n"
        f"```python\n{template_text}\n```\n\n"
        f"After completing the file, validate it locally (validation runs a "
        f"1-epoch local dry-run), then submit a single full training job to the "
        f"Euler HPC cluster with seed {seed} -- do not submit a separate cluster "
        f"dry-run job. Monitor the job to completion. Then evaluate the trained "
        f"model by calling the `evaluate_model` tool (which runs the EngiBench "
        f"metric harness) -- do NOT compute your own metrics. Report the metrics "
        f"it returns. Do not ask for clarification."
    )


class TrainingCodeConfig(TypedDict):
    seed: int
    tier: str
    verbosity: str


def create_training_code_prompts(
    style: str,
    *,
    template_loader: Callable[[str], str] = _load_blanked_template,
) -> list[dict]:
    """Return the list of training-code-generation prompts for a style.

    ``template_loader`` is injectable so tests can supply a deterministic
    blanked template without reading the source-of-truth from disk.
    """
    if style not in PROMPT_STYLES:
        raise ValueError(
            f"Unknown prompt style '{style}'. Available: {sorted(PROMPT_STYLES)}"
        )

    style_config = PROMPT_STYLES[style]
    tier = style_config["tier"]
    verbosity = style_config["verbosity"]
    template_text = template_loader(tier)

    prompts: list[dict] = []
    for i, seed in enumerate(SEEDS):
        prompt_text = _build_prompt(
            tier=tier, verbosity=verbosity, seed=seed, template_text=template_text
        )
        prompts.append(
            {
                "prompt": prompt_text,
                "prompt_style": style,
                "conditions": {
                    "seed": seed,
                    "tier": tier,
                    "verbosity": verbosity,
                    "algorithm": SOURCE_ALGORITHM,
                    "problem_id": "beams2d",
                },
                "metadata": {
                    "problem_type": "training_code_beams2d",
                    "tier": tier,
                    "verbosity": verbosity,
                    "blanked_regions": style_config["blanked_regions"],
                    "capability": style_config["capability"],
                    "prompt_style": style,
                    "prompt_style_description": style_config["description"],
                    "success_criteria": style_config["success_criteria"],
                    "reference_algorithms": REFERENCE_ALGORITHMS,
                    "expected_workflow_steps": [
                        tc["name"] for tc in style_config["optimal_tool_calls"]
                    ],
                },
                # Efficiency scoring: the HPC training-code workflow, not the
                # optimize/simulate/render default evaluate_agent.py falls back to.
                "optimal_tool_calls": style_config["optimal_tool_calls"],
                "optimal_call_count": style_config["optimal_call_count"],
                "target": {},
                "example_id": i,
                "dataset_split": "test",
            }
        )
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate training-code-generation prompts for training_code_beams2d"
    )
    parser.add_argument(
        "--style",
        type=str,
        default="t2-terse",
        choices=sorted(PROMPT_STYLES),
        help="Prompt style (tier + contract verbosity). Default: t2-terse",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split label used in the output filename (default: test)",
    )
    args = parser.parse_args()

    style_config = PROMPT_STYLES[args.style]
    tier = style_config["tier"]

    print("=" * 60)
    print("TRAINING_CODE_BEAMS2D PROMPT GENERATION")
    print("=" * 60)
    print()
    print(f"Style:     {args.style}")
    print(f"Tier:      {tier.upper()} ({style_config['capability']})")
    print(f"Verbosity: {style_config['verbosity']}")
    print(f"Regions:   {', '.join(style_config['blanked_regions'])}")
    print(f"Seeds:     {SEEDS}")
    print(f"Source:    {SOURCE_OF_TRUTH}")
    print()

    prompts = create_training_code_prompts(style=args.style)
    n = len(prompts)

    output_dir = Path(__file__).parent / "data" / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = (
        output_dir
        / f"training_code_beams2d_prompts_{n}_samples_{args.split}_{args.style}.json"
    )
    with output_file.open("w") as f:
        json.dump(prompts, f, indent=2)

    print(f"Generated {n} prompt(s):")
    for i, p in enumerate(prompts):
        cfg = p["conditions"]
        print(
            f"  Prompt {i}: seed={cfg['seed']}, tier={cfg['tier']}, verbosity={cfg['verbosity']}"
        )
    print(f"\nSaved to: {output_file}")
    print("\nDone!")


if __name__ == "__main__":
    main()
