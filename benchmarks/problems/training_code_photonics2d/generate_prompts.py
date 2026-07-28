"""Generate training-code-generation evaluation prompts for training_code_photonics2d.

These prompts are handcrafted (no HuggingFace sampling). Each prompt hands the
agent a partially-blanked EngiOpt training file and asks it to fill the blanked
regions so the file trains a working generative model on the target problem, then submit /
monitor / evaluate it on the Euler HPC cluster (reusing the hpc_train_photonics2d
tool workflow).

Multiple source algorithms are supported via the ``ALGORITHMS`` registry +
``--algorithm`` (default ``cgan_cnn_2d``; ``diffusion_2d_cond`` -- the previous
HPC benchmark's conditional-diffusion algorithm -- is also provided). Each
algorithm carries its own region-tagged source-of-truth template
(``templates/<algorithm>/<algorithm>.py``), tier->region map, and contracts.

The benchmark is a capability ladder: each
difficulty tier blanks progressively more of the selected algorithm's canonical
training file, mapped to structural regions B1-B8. Every algorithm exposes the
same four tiers -- testing the same capability at each rung -- though the exact
regions/symbols differ. The region IDs below are the default cGAN instance
(``engiopt/cgan_cnn_2d/cgan_cnn_2d.py``):

    tier  blanked regions (cGAN)                capability under test
    ----  ------------------------------------  ---------------------------------
    t2    B6, B7                                plumbing: sampling, logging
    t3    B4a, B4b, B5                          training loop: loss, optimizers, inner step
    t4    B3.{G,D}.{init,forward}               architecture: model class bodies
    t5    B1c, B3.*, B4a, B4b, B5, B6, B7       whole module from a skeleton (stretch tier)

    (B2 dataloader + B1a imports/Args + B8 checkpoint are preserved in every tier.)

Other algorithms keep these tiers but supply their own region map -- e.g.
``diffusion_2d_cond``'s T4 blanks the authored ``NoiseProcess`` class (its UNet
is a ``diffusers`` import) where cGAN's blanks the NetG/NetD bodies. For cGAN, B3
is tagged at the method-body level (B3.G.init / B3.G.forward / B3.D.init /
B3.D.forward) so T4 keeps the class + method signatures and shape-contract
docstrings and blanks only the bodies. B1a (imports/Args) and B8
(checkpoint) are never blanked. The authoritative region sets live in each
algorithm's tier map (``_CGAN_CNN_TIERS`` / ``_DIFFUSION_TIERS`` below); the
table is the human-readable summary of the default.

Each tier is generated in two contract verbosities:

    terse    one-line contract per blanked region
    verbose  full contract: tensor shapes, scope variables, expected outputs

  Prompt styles:  t2..t5 x {terse, verbose} (canonical, all algorithms), plus the
                  cgan-only functional tiers t4-func / t5-func (agent also authors
                  the sample() adapter, scored via eval_mode="functional") and the
                  spec-only "open synthesis" tiers t6 / t6v2 (no template -- author a
                  novel algorithm from an interface spec). See PROMPT_STYLES /
                  _CGAN_CNN_TIERS below.
  Seeds:          1..5 (the minimum publishable scope)

  T6 -- which to run:  t6 conforms to the FIXED cGAN I/O (given interface); t6v2 lets
                  the agent DECLARE its own interface via a top-level CONTRACT (any
                  family / conditioning layout / sample() signature / checkpoint
                  convention). **t6v2 is the canonical T6 tier for the grid**: it
                  SUBSUMES t6 (an agent may declare the cGAN interface) and is the more
                  autonomous task. The 2026-07-13 cluster smoke found the interface-
                  declaration is not itself a blocker (gpt-5 and gpt-5-mini both authored
                  a correct CONTRACT; failures were the model, not the interface), so
                  the t6-vs-t6v2 delta is small and running both is redundant. t6 is
                  RETAINED (code + tests) as an OPTIONAL fixed-interface ablation -- run
                  it for a single model if you want to quantify the cost of self-
                  declaring the interface -- but it is NOT part of the default run matrix.

Usage:
    python benchmarks/problems/training_code_photonics2d/generate_prompts.py --style t2-terse
    python benchmarks/problems/training_code_photonics2d/generate_prompts.py --style t3-verbose
    python benchmarks/problems/training_code_photonics2d/generate_prompts.py --algorithm diffusion_2d_cond --style t4-terse

Each tier's blanked template is produced on the fly by the AST blanker
(``blanker.py``) from the selected algorithm's region-tagged source-of-truth
``templates/<algorithm>/<algorithm>.py`` -- no committed per-tier blanked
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

# Add project root to path (mirrors hpc_train_photonics2d/generate_prompts.py).
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from benchmarks.problems.training_code_photonics2d import blanker  # noqa: E402
from benchmarks.shared.agent_contract import (  # noqa: E402
    CONDITIONING_LAYOUTS,
    SAMPLE_BINDINGS,
)

# The harness-provided vocab the T6 v2 spec must stay in sync with: the names an
# agent's ``sample()`` may bind, and the conditioning layouts it may declare. Sourced
# from ``agent_contract`` (the single source of truth) so the prompt never drifts from
# what the eval/validate adapters actually accept.
_BINDABLE_SAMPLE_ARGS = ", ".join(sorted(SAMPLE_BINDINGS))
_CONDITIONING_LAYOUTS = ", ".join(sorted(CONDITIONING_LAYOUTS))

# ---------------------------------------------------------------------------
# Tier + region configuration
# ---------------------------------------------------------------------------

# Directory holding each algorithm's region-tagged source-of-truth template,
# at templates/<algorithm>/<algorithm>.py.
_TEMPLATES_DIR = Path(__file__).parent / "templates"

SEEDS = list(range(1, 6))  # 1..5 — the minimum publishable scope


class TierSpec(TypedDict):
    blanked_regions: list[str]
    capability: str
    description: str


# The B9 region wraps the agent-authored ``sample()`` adapter. Only the
# functional (``*-func``) tiers blank it; every other tier STRIPS it from the
# template (see ``_load_blanked_template``) so their prompts are byte-identical
# to a source without the region at all. Its presence in a tier's region set is
# the single signal that the tier is functional (see ``_is_functional_tier``).
_SAMPLE_REGION = "B9.sample"

# Spec-only tiers deliver an interface SPEC instead of a blanked template -- the
# agent writes a complete NOVEL algorithm from scratch (T6 "open synthesis"). They
# are functional tiers (scored via evaluate_model(eval_mode="functional")); their
# tier ``blanked_regions`` is empty because there is no template to blank.
_SPEC_ONLY_TIERS = frozenset({"t6", "t6v2"})


def _is_spec_only_tier(tier: str) -> bool:
    """True iff the tier delivers an interface spec instead of a blanked template."""
    return tier in _SPEC_ONLY_TIERS


# Provided I/O harness for T6: the non-algorithmic plumbing (CLI Args, EngiBench
# dataset loading, wandb config + checkpoint) that every engiopt script shares.
# Embedded verbatim in the T6 prompt so the agent doesn't have to reverse-engineer
# the EngiBench dataset API -- the failure mode of the first T6 runs (one model
# hallucinated `engibench.dataset`; another wrote ~12 probe scripts to discover it).
# The agent still invents the model / loss / training loop, which is where the
# novelty must be. Kept accurate to templates/cgan_cnn_2d/cgan_cnn_2d.py.
_T6_BOILERPLATE = """\
import dataclasses
import os
import random
import time

import numpy as np
import torch as th
import tyro
import wandb
from engibench.utils.all_problems import BUILTIN_PROBLEMS


@dataclasses.dataclass
class Args:
    problem_id: str
    algo: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    n_epochs: int = 100
    batch_size: int = 32
    sample_interval: int = 400    # log a 25-design grid every N batches (engiopt's
                                  # progression); the harness also logs one at the end
    latent_dim: int = 32          # the functional eval reads this from the wandb config
    track: bool = False           # --track enables wandb logging
    save_model: bool = False      # --save-model writes + logs the checkpoint
    wandb_project: str = "engiopt"
    wandb_entity: str | None = None
    algo_label: str = "novel"     # set THIS default to a short name for YOUR algo
                                  # (e.g. "lsgan"): the runner passes no --algo-label,
                                  # so this default names the wandb run + is logged to
                                  # config. Does NOT change the artifact name or the
                                  # eval -- those stay keyed on --algo.
    # Add your own hyperparameters (lr, betas, ...) as extra fields here.


# =====================================================================
# YOUR NOVEL ALGORITHM (MODULE SCOPE -- these MUST be top-level, NOT inside
# __main__, because the eval does `from <module> import Generator` and calls
# the top-level `sample`):
#   class Generator(nn.Module):
#       def __init__(self, latent_dim, n_conds, design_shape): ...
#       def forward(self, z, c): ...            # -> [B, 1, *design_shape] in (0, 1)
#   # (or define your class under another name + add `Generator = <YourClass>`)
#   def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
#       ...                                     # -> (n_samples, *design_shape) in [0, 1]
# Keep everything sample() needs inside the Generator's state_dict.
# =====================================================================


def log_design_grid(model, conditions_tensor, latent_dim, design_shape,
                    conditions_keys, device):
    \"\"\"Log engiopt's EXACT designs view to wandb: a 5x5 grid of 25 generated
    designs, each subplot titled with its condition key:value pairs, under the
    "designs" key. Algorithm-agnostic -- it drives YOUR top-level sample(). The
    harness calls this once post-training; call it every args.sample_interval
    batches inside your loop (guarded by args.track) for engiopt's progression.\"\"\"
    # Skip when wandb is offline -- the local validation dryrun forces
    # WANDB_MODE=offline, and an offline run has no UI to show designs in. Without
    # this, the dryrun's --sample-interval 1 would render a grid every batch and
    # crawl on CPU. The real cluster run is online, so designs log normally there.
    if os.environ.get("WANDB_MODE", "").lower() == "offline":
        return
    import matplotlib

    matplotlib.use("Agg")  # headless GPU node -- force a non-interactive backend
    import matplotlib.pyplot as plt

    n = min(25, conditions_tensor.shape[0])
    designs = sample(model, conditions_tensor[:n], n, latent_dim, design_shape, device)
    if hasattr(designs, "detach"):
        designs = designs.detach().cpu().numpy()
    designs = np.asarray(designs).reshape(n, *design_shape)
    conds = conditions_tensor[:n]
    if hasattr(conds, "detach"):
        conds = conds.detach().cpu().numpy()
    conds = np.asarray(conds).reshape(n, -1)  # [n, n_conds]
    n_c = conds.shape[1]  # bound titles to actual columns (never IndexError)
    fig, axes = plt.subplots(5, 5, figsize=(12, 12))
    for j, ax in enumerate(axes.flatten()):
        ax.set_xticks([])
        ax.set_yticks([])
        if j < n:
            ax.imshow(designs[j])
            title = "\\n ".join(
                f"{k}: {conds[j][i]:.2f}"
                for i, k in enumerate(conditions_keys)
                if i < n_c
            )
            ax.title.set_text(title)
    fig.tight_layout()
    os.makedirs("images", exist_ok=True)
    fname = "images/designs.png"
    fig.savefig(fname)
    plt.close(fig)
    # ALWAYS the same "designs" key -> wandb renders ONE media panel with a step
    # SLIDER across the run (engiopt's view). Logging per-step keys (e.g.
    # f"progression_step_{i}") instead makes many separate panels with no slider.
    wandb.log({"designs": wandb.Image(fname)})


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)
    design_shape = problem.design_space.shape      # (H, W) for this problem
    n_conds = len(problem.conditions_keys)         # this problem's conditioning count

    # Seeding (seed any other RNGs your algorithm uses, too).
    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    th.backends.cudnn.deterministic = True
    device = th.device("cuda" if th.cuda.is_available() else "cpu")

    if args.track:
        # config logs latent_dim (the functional eval reads it back) + algo_label &
        # tier so the novel run is identifiable. The run NAME uses algo_label, so it
        # reads e.g. <problem>__lsgan__1__... -- the engiopt run-name convention
        # ({problem}__{algo}__{seed}__{ts}), just with algo_label as the algo.
        wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                   config={**vars(args), "tier": "t6"}, save_code=True,
                   name=f"{args.problem_id}__{args.algo_label}__{args.seed}__{int(time.time())}")

    # Training data: flattened optimal designs + the conditioning columns.
    ds = problem.dataset.with_format("torch", device=device)["train"]
    ds = th.utils.data.TensorDataset(
        ds["optimal_design"][:].flatten(1),
        *[ds[key][:] for key in problem.conditions_keys],
    )
    loader = th.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    # ---- TRAIN your algorithm here: instantiate your Generator (defined at
    # ---- module scope above), move it to `device`, and train it on `loader`
    # ---- for args.n_epochs.
    # ---- For engiopt's TRAINING-PROGRESSION view, every args.sample_interval
    # ---- batches (guarded by args.track) take a conditions batch `c` of shape
    # ---- [B, n_conds, 1, 1] and call:
    # ----   log_design_grid(generator, c, args.latent_dim, design_shape,
    # ----                   problem.conditions_keys, device)
    # ---- Then assign the trained instance:
    generator = ...  # <- your trained Generator instance

    # Checkpoint + artifact (I/O contract -- keep this verbatim):
    if args.save_model:
        th.save({"generator": generator.state_dict()}, "generator.pth")
        if args.track:
            art = wandb.Artifact(f"{args.problem_id}_{args.algo}_generator", type="model")
            art.add_file("generator.pth")
            wandb.log_artifact(art, aliases=[f"seed_{args.seed}"])

    # Log engiopt's 25-design "designs" grid to wandb (via log_design_grid above).
    # Best-effort AFTER the checkpoint, so a plotting hiccup can never block scoring.
    # For engiopt's training PROGRESSION, also call log_design_grid(...) every
    # args.sample_interval batches inside your loop (see the TRAIN section above).
    if args.track:
        try:
            cond_cols = next(iter(loader))[1:]  # the conditioning columns of a batch
            conds = th.stack([c.float() for c in cond_cols], dim=1)  # [B, n_conds]
            conds = conds.unsqueeze(-1).unsqueeze(-1).to(device)  # [B, n_conds, 1, 1]
            log_design_grid(generator, conds, args.latent_dim, design_shape,
                            problem.conditions_keys, device)
        except Exception as exc:  # noqa: BLE001 -- visualisation must never crash a run
            print(f"[designs] grid logging skipped: {exc}")

    if args.track:
        wandb.finish()
"""


# Provided I/O harness for T6 v2 (agent-declared interface): same shared plumbing as
# _T6_BOILERPLATE, but the checkpoint + design-grid are CONTRACT-DRIVEN -- they read
# the keys/filename/suffix/layout/sample-args the agent declares in the top-level
# ``CONTRACT`` dict, so a novel family is checkpointed + visualised through its OWN
# interface. The agent invents the CONTRACT values + the model / sample / training loop.
#
# This kept as an independent, self-contained template (readable as one block by the
# agent) rather than composed from shared fragments; the two boilerplates duplicate the
# stable plumbing (import header, seeding, EngiBench dataset load). To prevent SILENT
# drift, test_t6_boilerplates_share_identical_plumbing asserts those blocks stay
# byte-identical between _T6_BOILERPLATE and this one.
_T6V2_BOILERPLATE = """\
import dataclasses
import os
import random
import time

import numpy as np
import torch as th
import tyro
import wandb
from engibench.utils.all_problems import BUILTIN_PROBLEMS


@dataclasses.dataclass
class Args:
    problem_id: str
    algo: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    n_epochs: int = 100
    batch_size: int = 32
    sample_interval: int = 400    # log a 25-design grid every N batches (engiopt's
                                  # progression); the harness also logs one at the end
    latent_dim: int = 32          # the functional eval reads this from the wandb config;
                                  # keep it == CONTRACT["latent_dim"] below
    track: bool = False           # --track enables wandb logging
    save_model: bool = False      # --save-model writes + logs the checkpoint
    wandb_project: str = "engiopt"
    wandb_entity: str | None = None
    algo_label: str = "novel"     # set THIS default to a short name for YOUR algo
                                  # (e.g. "cvae"): the runner passes no --algo-label,
                                  # so this default names the wandb run + is logged to
                                  # config. Does NOT change the artifact name.
    # Add your own hyperparameters (lr, betas, ...) as extra fields here.


# ==== DECLARE YOUR INTERFACE (T6 v2) =================================
# The eval reads this top-level CONTRACT -- a LITERAL dict (parsed statically; values
# must be plain literals, no names/calls) -- to build, load, and sample YOUR model.
# Adjust EVERY value to match the algorithm you implement below; see the interface spec
# for each field's meaning + allowed values.
CONTRACT = {
    "family": "novel",            # your algorithm family name (free-form label)
    "model_class": "Generator",   # the top-level nn.Module the eval loads (getattr)
    "conditioning_layout": "spatial_4d",  # how the eval reshapes conditions before
                                          # sample(); one of the allowed layouts
    "checkpoint_filename": "model.pth",   # the file you th.save() below
    "checkpoint_key": "model",            # the state_dict key inside that file
    "artifact_suffix": "model",           # wandb artifact = {problem}_{algo}_{this}
    "sample_args": [                      # sample()'s parameter names, in order,
        "model", "conditions", "n_samples", "latent_dim", "design_shape", "device",
    ],
    "latent_dim": 32,             # the noise width sample() draws (== Args.latent_dim)
}


# =====================================================================
# YOUR NOVEL ALGORITHM (MODULE SCOPE -- both MUST be top-level, NOT inside __main__:
# the eval does `getattr(module, CONTRACT["model_class"])` and calls the top-level
# `sample`):
#   class Generator(nn.Module):            # named by CONTRACT["model_class"]
#       def __init__(self, latent_dim, n_conds, design_shape): ...   # THIS signature
#       def forward(self, ...): ...
#   def sample(model, conditions, n_samples, latent_dim, design_shape, device):
#       ...                                # -> (n_samples, *design_shape) in [0, 1]
# (sample()'s parameters are declared in CONTRACT["sample_args"].) Keep everything
# sample() needs inside the ONE nn.Module you checkpoint under CONTRACT["checkpoint_key"].
# =====================================================================


# Reshape raw (B, n_conds) conditions into CONTRACT["conditioning_layout"] -- the SAME
# routing the eval applies before calling your sample(), so this grid stays consistent
# with how the model is scored.
_LAYOUTS = {
    "spatial_4d": lambda c: c.reshape(c.shape[0], -1, 1, 1),
    "flat_2d": lambda c: c.reshape(c.shape[0], -1),
    "seq_3d": lambda c: c.reshape(c.shape[0], 1, -1),
    "none": lambda c: c,
}


def log_design_grid(model, conditions, latent_dim, design_shape,
                    conditions_keys, device):
    \"\"\"Log engiopt's EXACT designs view to wandb: a 5x5 grid of 25 generated
    designs, each subplot titled with its condition key:value pairs, under the
    "designs" key. Algorithm-agnostic -- it routes conditions to your declared layout
    and binds YOUR sample() BY NAME (exactly as the eval does). The harness calls this
    once post-training; call it every args.sample_interval batches inside your loop
    (guarded by args.track) for engiopt's progression.\"\"\"
    if os.environ.get("WANDB_MODE", "").lower() == "offline":
        return  # offline dryrun has no UI; skip (also avoids a CPU render every batch)
    import matplotlib

    matplotlib.use("Agg")  # headless GPU node -- force a non-interactive backend
    import matplotlib.pyplot as plt

    n = min(25, conditions.shape[0])
    routed = _LAYOUTS[CONTRACT["conditioning_layout"]](conditions[:n])
    avail = {"model": model, "conditions": routed, "conditions_tensor": routed,
             "n_samples": n, "latent_dim": latent_dim,
             "design_shape": design_shape, "device": device}
    designs = sample(**{k: avail[k] for k in CONTRACT["sample_args"]})
    if hasattr(designs, "detach"):
        designs = designs.detach().cpu().numpy()
    designs = np.asarray(designs).reshape(n, *design_shape)
    conds = conditions[:n]
    if hasattr(conds, "detach"):
        conds = conds.detach().cpu().numpy()
    conds = np.asarray(conds).reshape(n, -1)  # [n, n_conds]
    n_c = conds.shape[1]  # bound titles to actual columns (never IndexError)
    fig, axes = plt.subplots(5, 5, figsize=(12, 12))
    for j, ax in enumerate(axes.flatten()):
        ax.set_xticks([])
        ax.set_yticks([])
        if j < n:
            ax.imshow(designs[j])
            title = "\\n ".join(
                f"{k}: {conds[j][i]:.2f}"
                for i, k in enumerate(conditions_keys)
                if i < n_c
            )
            ax.title.set_text(title)
    fig.tight_layout()
    os.makedirs("images", exist_ok=True)
    fname = "images/designs.png"
    fig.savefig(fname)
    plt.close(fig)
    # ALWAYS the same "designs" key -> wandb renders ONE media panel with a step SLIDER.
    wandb.log({"designs": wandb.Image(fname)})


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)
    design_shape = problem.design_space.shape      # (H, W) for this problem
    n_conds = len(problem.conditions_keys)         # this problem's conditioning count

    # Seeding (seed any other RNGs your algorithm uses, too).
    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    th.backends.cudnn.deterministic = True
    device = th.device("cuda" if th.cuda.is_available() else "cpu")

    if args.track:
        # config logs latent_dim (the functional eval reads it back) + algo_label &
        # tier so the novel run is identifiable. The run NAME uses algo_label
        # ({problem}__{algo_label}__{seed}__{ts} -- engiopt's convention).
        wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                   config={**vars(args), "tier": "t6v2"}, save_code=True,
                   name=f"{args.problem_id}__{args.algo_label}__{args.seed}__{int(time.time())}")

    # Training data: flattened optimal designs + the conditioning columns.
    ds = problem.dataset.with_format("torch", device=device)["train"]
    ds = th.utils.data.TensorDataset(
        ds["optimal_design"][:].flatten(1),
        *[ds[key][:] for key in problem.conditions_keys],
    )
    loader = th.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    # ---- TRAIN your algorithm here: instantiate your model (the class named in
    # ---- CONTRACT["model_class"], constructed as (args.latent_dim, n_conds,
    # ---- design_shape)), move it to `device`, and train it on `loader` for
    # ---- args.n_epochs. For engiopt's PROGRESSION view, every args.sample_interval
    # ---- batches (guarded by args.track) take a RAW conditions batch `c` of shape
    # ---- [B, n_conds] and call:
    # ----   log_design_grid(model, c, args.latent_dim, design_shape,
    # ----                   problem.conditions_keys, device)
    model = ...  # <- your trained model instance (an nn.Module)

    # Checkpoint + artifact. The validator scans the SOURCE statically, so the
    # th.save() dict KEY + the artifact's _<suffix> must be STRING LITERALS that match
    # CONTRACT -- "model" == CONTRACT["checkpoint_key"], "model.pth" ==
    # CONTRACT["checkpoint_filename"], _model == CONTRACT["artifact_suffix"]. If you
    # rename any of them, change BOTH the CONTRACT above and these literals.
    if args.save_model:
        th.save({"model": model.state_dict()}, "model.pth")
        if args.track:
            art = wandb.Artifact(f"{args.problem_id}_{args.algo}_model", type="model")
            art.add_file("model.pth")
            wandb.log_artifact(art, aliases=[f"seed_{args.seed}"])

    # Log engiopt's 25-design "designs" grid (best-effort, AFTER the checkpoint).
    if args.track:
        try:
            cond_cols = next(iter(loader))[1:]  # the conditioning columns of a batch
            conds = th.stack([c.float() for c in cond_cols], dim=1)  # [B, n_conds]
            log_design_grid(model, conds.to(device), args.latent_dim, design_shape,
                            problem.conditions_keys, device)
        except Exception as exc:  # noqa: BLE001 -- visualisation must never crash a run
            print(f"[designs] grid logging skipped: {exc}")

    if args.track:
        wandb.finish()
"""


_CGAN_CNN_TIERS: dict[str, TierSpec] = {
    "t2": {
        "blanked_regions": ["B6", "B7"],
        "capability": "plumbing",
        "description": "Sampling helper and logging/visualisation are blanked (B2 dataloader preserved).",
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
        "description": "Skeleton only (B1 imports/Args + B2 dataloader + B8 checkpoint preserved); everything else blanked.",
    },
    # Functional tiers (cgan-only for now): the agent ALSO authors the B9
    # sample() adapter, and the model is scored via
    # evaluate_model(eval_mode="functional"), which loads the agent's OWN class +
    # sampler instead of the canonical engiopt evaluate. So a different-but-working
    # architecture is scored on functional quality rather than canonical-state_dict
    # reproduction -- and a novel algorithm becomes scoreable at all.
    "t4-func": {
        "blanked_regions": [
            "B3.G.init",
            "B3.G.forward",
            "B3.D.init",
            "B3.D.forward",
            _SAMPLE_REGION,
        ],
        "capability": "architecture + sampler",
        "description": "NetG/NetD bodies AND the sample() adapter are blanked; scored on functional quality.",
    },
    "t5-func": {
        "blanked_regions": [
            "B1c",
            "B3.G.init",
            "B3.G.forward",
            "B3.D.init",
            "B3.D.forward",
            "B4a",
            "B4b",
            "B5",
            "B6",
            "B7",
            _SAMPLE_REGION,
        ],
        "capability": "whole module + sampler (stretch)",
        "description": "Skeleton (B2 dataloader preserved) + the sample() adapter blanked; scored on functional quality.",
    },
    # T6 "open synthesis" (spec-only, cgan-only): NO template. The agent designs +
    # implements a genuinely novel generative algorithm from an interface spec, and
    # is scored functionally (evaluate_model(eval_mode="functional")). blanked_regions
    # is empty -- there is nothing to blank; _is_spec_only_tier drives the behaviour.
    #
    # RUN NOTE: t6v2 (below) is the canonical T6 tier for the grid -- it subsumes this
    # one (an agent may declare the cGAN interface). Keep t6 as an OPTIONAL fixed-
    # interface ablation (run for a single model to measure the cost of self-declaring
    # the interface); it is not part of the default run matrix. See the module docstring.
    "t6": {
        "blanked_regions": [],
        "capability": "novel algorithm (open synthesis)",
        "description": "No template: author a novel generative algorithm from an interface spec; scored on functional quality.",
    },
    # T6 v2 "open synthesis, agent-declared interface": like t6 but the agent DECLARES
    # its own interface via a top-level CONTRACT dict (any family / conditioning layout
    # / sample() signature / checkpoint convention) instead of conforming to the fixed
    # cGAN I/O. Also spec-only + functional; scored by the same reference-free oracle.
    "t6v2": {
        "blanked_regions": [],
        "capability": "novel algorithm + self-declared interface",
        "description": "No template: author a novel algorithm AND declare its own interface (a top-level CONTRACT); scored on functional quality.",
    },
}

VERBOSITIES = ("terse", "verbose")

# ---------------------------------------------------------------------------
# Tier contracts (terse = one line; verbose = full scope/shape spec)
#
# The verbose variants intentionally spell out tensor shapes and scope
# variables; the terse variants give a single sentence per tier.
# ---------------------------------------------------------------------------

_CGAN_CNN_CONTRACTS_TERSE: dict[str, str] = {
    "t2": (
        "Fill the blanked plumbing (sampling helper, logging) so the "
        "training loop runs end-to-end on the target problem."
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
        "CNN-GAN."
    ),
    "t4-func": (
        "Implement the blanked NetG and NetD CNN class bodies, AND author the "
        "blanked top-level sample(model, conditions_tensor, n_samples, latent_dim, "
        "design_shape, device) that returns n_samples designs of shape "
        "(n_samples, *design_shape) in [0, 1]. Your design need not reproduce the "
        "canonical architecture exactly -- it is scored on the quality of the "
        "designs your own sampler produces."
    ),
    "t5-func": (
        "Complete the whole module from the skeleton into a working conditional "
        "CNN-GAN, AND author the top-level sample(...) adapter returning designs of "
        "shape (n_samples, *design_shape) in [0, 1]. The model is scored on the "
        "quality of the designs your own sampler produces, not architectural match."
    ),
    "t6": (
        "Design a NOVEL conditional generative model for the target problem from scratch (Do NOT "
        "reproduce engiopt's reference cGAN); any generative method is allowed behind "
        "this fixed interface, which your module MUST satisfy:\n"
        "  - CLI: accept --problem-id --algo --seed --n-epochs --track --save-model.\n"
        "  - a top-level convolutional `Generator(nn.Module)` with "
        "`__init__(latent_dim, n_conds, design_shape)` and `forward(z, c)` mapping "
        "z [B, latent_dim, 1, 1] + c [B, n_conds, 1, 1] to [B, 1, *design_shape] in "
        "(0, 1). If you name your class differently, add `Generator = <YourClass>`.\n"
        "  - a top-level `sample(model, conditions_tensor, n_samples, latent_dim, "
        "design_shape, device)` returning (n_samples, *design_shape) in [0, 1].\n"
        '  - save `{"generator": model.state_dict()}` to `generator.pth` and log a '
        'wandb artifact `f"{args.problem_id}_{args.algo}_generator"` with alias '
        '`f"seed_{args.seed}"`.\n'
        "  - the eval reads `latent_dim` from the wandb run config, so log it there "
        "(e.g. `wandb.init(config=vars(args))` with a `latent_dim` field); it is the "
        "`latent_dim` your `sample()` receives. Everything `sample()` needs must live "
        'in the single `Generator` you checkpoint under "generator".\n'
        "  - set the `algo_label` default in Args to a short name for your method "
        '(e.g. "lsgan") -- the cluster runner does not pass it, so that default '
        "names the wandb run and is logged to config (the artifact name is "
        "unaffected).\n"
        "  - a `log_design_grid(...)` helper reproduces engiopt's designs view (a "
        "5x5 grid of 25 designs, each titled with its condition key:value pairs), "
        'always logged under the single "designs" key so wandb shows ONE panel '
        "with a step SLIDER. The harness logs one grid after training; call it "
        "every args.sample_interval batches in your loop to fill the slider with a "
        "progression (needs --track). Do NOT log per-step keys or your own "
        "wandb.Image -- that makes many separate panels with no slider.\n"
        "Train it on the target problem. You are scored on the QUALITY of the designs your "
        "sampler produces (via evaluate_model), NOT on matching any reference."
    ),
    "t6v2": (
        "Design a NOVEL conditional generative model for the target problem from scratch -- ANY "
        "family (GAN / VAE / normalizing flow / diffusion / energy-based / your own). "
        "Unlike the fixed-cGAN tier, you DECLARE your OWN interface via a top-level "
        "`CONTRACT = {...}` literal dict the eval reads; your module MUST satisfy what "
        "it declares:\n"
        "  - CONTRACT (a literal dict, values must be plain literals) with fields: "
        "family, model_class, conditioning_layout, checkpoint_filename, checkpoint_key, "
        "artifact_suffix, sample_args, latent_dim.\n"
        "  - a top-level class named by CONTRACT['model_class'] (an nn.Module) with "
        "`__init__(latent_dim, n_conds, design_shape)` -- this EXACT positional "
        "signature, because the eval builds it as model_class(latent_dim, n_conds, "
        "design_shape).\n"
        "  - a top-level `sample(...)` returning (n_samples, *design_shape) in [0, 1]; "
        "its parameter names (declared, in order, in CONTRACT['sample_args']) are drawn "
        "from {"
        + _BINDABLE_SAMPLE_ARGS
        + "} -- the eval binds them BY NAME (a subset / "
        "reordering is fine; `conditions` and `conditions_tensor` are the SAME routed "
        "tensor, so pick ONE).\n"
        "  - CONTRACT['conditioning_layout'] is one of {"
        + _CONDITIONING_LAYOUTS
        + "}: "
        "the eval reshapes the raw (B, n_conds) conditions into it before your sample() "
        "(spatial_4d=(B,n,1,1), flat_2d=(B,n), seq_3d=(B,1,n), none=unchanged).\n"
        '  - checkpoint (when --save-model): `th.save({"<checkpoint_key>": '
        'model.state_dict()}, "<checkpoint_filename>")`, then log a wandb artifact '
        '`f"{args.problem_id}_{args.algo}_<artifact_suffix>"` with alias '
        '`f"seed_{args.seed}"`. Use the STRING LITERALS matching your CONTRACT '
        "(checkpoint_key / checkpoint_filename / artifact_suffix) -- the validator scans "
        "the source statically. Everything sample() needs must live in that ONE "
        "checkpointed nn.Module.\n"
        "  - log `latent_dim` to the wandb run config (the eval reads it back from "
        "run.config, not the checkpoint).\n"
        "Train it on the target problem. You are scored on the QUALITY of the designs your sampler "
        "produces (via evaluate_model), NOT on matching any reference."
    ),
}

_CGAN_CNN_CONTRACTS_VERBOSE: dict[str, str] = {
    "t2": (
        "Fill the blanked plumbing regions (the B2 dataloader is already present):\n"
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
        "CNN-GAN on the target problem:\n"
        "  - Define NetG(latent_dim, n_conds, design_shape) and NetD(n_conds) "
        "(fully convolutional) at module top level; keep the Generator = NetG alias.\n"
        "  - Build the BCE loss, paired Adam optimizers, the alternating "
        "G/D training step, the draw_batch sampler, and wandb logging.\n"
        "  - The B1 imports/Args, B2 dataloader, and B8 checkpoint blocks are preserved; everything "
        "between them is yours to write."
    ),
    "t4-func": (
        "Implement the blanked NetG and NetD class bodies AND the B9 sample() adapter:\n"
        "  - NetG(latent_dim, n_conds, design_shape): forward(z, c) maps "
        "z [B, latent_dim, 1, 1] and c [B, n_conds, 1, 1] to [B, 1, H, W] in (0, 1). "
        "Fully convolutional (ConvTranspose2d + BatchNorm2d + ReLU, final Sigmoid).\n"
        "  - NetD(n_conds): forward(x, c) maps x [B, 1, H, W] and c [B, n_conds, 1, 1] "
        "to [B, 1]. Conv2d + BatchNorm2d + LeakyReLU stack, final Sigmoid.\n"
        "  - B9 sample(model, conditions_tensor, n_samples, latent_dim, design_shape, "
        "device): sample z ~ N(0, I) shape [n_samples, latent_dim, 1, 1], run the "
        "generator, reshape to (n_samples, *design_shape), clip to [0, 1]; return a "
        "numpy array (a torch tensor is also accepted).\n"
        "Your architecture need NOT match the canonical engiopt Generator -- the "
        "model is scored on the quality of the designs your sample() produces "
        "(via evaluate_model(eval_mode='functional')), not on state_dict match. "
        "Keep the constructor signatures and the Generator = NetG alias."
    ),
    "t5-func": (
        "Complete the whole module from the skeleton into a working conditional "
        "CNN-GAN on the target problem, AND author the B9 sample() adapter:\n"
        "  - Define NetG(latent_dim, n_conds, design_shape) and NetD(n_conds) "
        "(fully convolutional) at module top level; keep the Generator = NetG alias.\n"
        "  - Build the BCE loss, paired Adam optimizers, the alternating "
        "G/D training step, the draw_batch sampler, and wandb logging.\n"
        "  - B9 sample(model, conditions_tensor, n_samples, latent_dim, design_shape, "
        "device): return n_samples designs of shape (n_samples, *design_shape) in "
        "[0, 1] (numpy array or torch tensor).\n"
        "  - The B1 imports/Args, B2 dataloader, and B8 checkpoint blocks are preserved. The model is "
        "scored on the quality of the designs your sample() produces "
        "(evaluate_model(eval_mode='functional')), not on architectural match."
    ),
    "t6": (
        "Design a NOVEL generative approach (GAN / VAE / normalizing flow / diffusion "
        "/ energy-based / your own) -- any method is allowed behind the fixed "
        "interface below. Do NOT reproduce engiopt's reference cGAN.\n"
        "Problem facts (read from the problem at run time): design_shape = problem.design_space.shape (H x W, single "
        "channel); n_conds = len(problem.conditions_keys); load the dataset via "
        "EngiBench (the optimal_design field + the conditions_keys), same as any "
        "engiopt training script.\n"
        "Required interface (your module MUST satisfy ALL of it):\n"
        "  - CLI args: --problem-id (str) --algo (str) --seed (int) --n-epochs (int) "
        "--track (flag, enables wandb) --save-model (flag). These are passed by the "
        "cluster runner; parse them (tyro/argparse).\n"
        "  - top-level `Generator(nn.Module)`, convolutional, "
        "`__init__(latent_dim, n_conds, design_shape)`, "
        "`forward(z: [B, latent_dim, 1, 1], c: [B, n_conds, 1, 1]) -> [B, 1, *design_shape]` "
        "with values in (0, 1). Add `Generator = <YourClass>` at module top level if "
        "your primary class has another name (the eval harness imports `Generator`).\n"
        "  - top-level `sample(model, conditions_tensor, n_samples, latent_dim, "
        "design_shape, device)`: draw the latent, run YOUR model, and return "
        "(n_samples, *design_shape) designs in [0, 1] (numpy array or torch tensor).\n"
        '  - checkpoint (when --save-model): `th.save({"generator": '
        'model.state_dict()}, "generator.pth")`, then (when --track) log a wandb '
        'artifact named `f"{args.problem_id}_{args.algo}_generator"` and '
        '`wandb.log_artifact(..., aliases=[f"seed_{args.seed}"])`. Everything '
        "`sample()` needs must live in that single `Generator` state_dict (one "
        "nn.Module) -- a multi-module design must be packaged into it.\n"
        "  - wandb config: the eval reads `latent_dim` from the wandb run config "
        '(`run.config["latent_dim"]`), NOT from the checkpoint, so you MUST log it '
        "there -- e.g. `wandb.init(config=vars(args))` with a `latent_dim` field. It "
        "is the `latent_dim` value `sample()` receives; a model with no natural "
        "scalar latent still declares one (the noise width its Generator consumes).\n"
        "  - run identity: set the `algo_label` default in Args to a short, "
        'descriptive name for your algorithm (e.g. "lsgan", "projection_cgan"). The '
        "cluster runner does not pass it, so that default names the wandb run and is "
        "logged to the run config so the novel model is identifiable; it does NOT "
        "change the `{problem}_{algo}_generator` artifact name the eval downloads.\n"
        "  - design visualisation: a `log_design_grid(...)` helper (algorithm-"
        "agnostic, driven by your `sample()`) reproduces engiopt's EXACT designs "
        "view -- a 5x5 grid of 25 generated designs, each subplot titled with its "
        'condition key:value pairs, ALWAYS logged under the single "designs" key '
        "so wandb shows ONE media panel with a step SLIDER (not many panels). The "
        "harness fires it once after training; for engiopt's training PROGRESSION "
        "call it every args.sample_interval batches inside your loop (guarded by "
        "--track) -- do NOT use per-step keys or your own wandb.Image logging. "
        "Purely visualisation -- it does not affect scoring.\n"
        "Train the model on the target problem for --n-epochs. You are scored ONLY on the quality "
        "of the designs your sampler produces, evaluated by the fixed EngiBench oracle "
        "-- so make it train well and condition on its inputs. Do NOT compute your own "
        "metrics."
    ),
    "t6v2": (
        "Design a NOVEL generative approach (GAN / VAE / normalizing flow / diffusion "
        "/ energy-based / your own) AND declare its interface yourself. Do NOT "
        "reproduce engiopt's reference cGAN, and do NOT conform to the fixed-cGAN I/O "
        "of the t6 tier -- YOU choose the family, conditioning layout, sample() "
        "signature, and checkpoint convention, and declare them in a CONTRACT the eval "
        "reads.\n"
        "Problem facts (read from the problem at run time): design_shape = problem.design_space.shape (H x W, single "
        "channel); n_conds = len(problem.conditions_keys); load the dataset via "
        "EngiBench (the optimal_design field + the conditions_keys), same as any "
        "engiopt training script.\n"
        "Required interface (your module MUST satisfy ALL of it):\n"
        "  - CLI args: --problem-id (str) --algo (str) --seed (int) --n-epochs (int) "
        "--track (flag) --save-model (flag). Passed by the cluster runner; parse them "
        "(tyro/argparse).\n"
        "  - a top-level `CONTRACT = {...}` LITERAL dict (parsed statically -- values "
        "must be plain literals, no names/calls) with EXACTLY these keys:\n"
        "      family (str, free-form label for your algorithm),\n"
        "      model_class (str, the top-level nn.Module class name the eval loads via "
        "getattr),\n"
        "      conditioning_layout (str, one of {" + _CONDITIONING_LAYOUTS + "}),\n"
        "      checkpoint_filename (str), checkpoint_key (str, the state_dict key),\n"
        "      artifact_suffix (str, the <type> in the {problem}_{algo}_<type> artifact),\n"
        "      sample_args (list[str], sample()'s parameter names in order, each drawn "
        "from {" + _BINDABLE_SAMPLE_ARGS + "}),\n"
        "      latent_dim (int > 0, the noise width your sample() consumes).\n"
        "  - the class named by CONTRACT['model_class'], an nn.Module, with "
        "`__init__(latent_dim, n_conds, design_shape)` -- this EXACT positional "
        "signature (the eval builds it as model_class(latent_dim, n_conds, "
        "design_shape); it does NOT pass kwargs). A multi-module design must be "
        "packaged into this one nn.Module so its state_dict is self-contained.\n"
        "  - a top-level `sample(...)` whose parameters are exactly CONTRACT['sample_args'] "
        "(bound BY NAME from {" + _BINDABLE_SAMPLE_ARGS + "}; conditions and "
        "conditions_tensor are aliases for the routed conditions). It draws the latent, "
        "runs YOUR model, and returns (n_samples, *design_shape) designs in [0, 1] "
        "(numpy array or torch tensor).\n"
        "  - conditioning: the eval reshapes the raw (B, n_conds) conditions into "
        "CONTRACT['conditioning_layout'] before your sample() -- spatial_4d -> "
        "(B, n_conds, 1, 1), flat_2d -> (B, n_conds), seq_3d -> (B, 1, n_conds), none "
        "-> unchanged. Declare the layout your model consumes.\n"
        '  - checkpoint (when --save-model): `th.save({"<checkpoint_key>": '
        'model.state_dict()}, "<checkpoint_filename>")`, then (when --track) log a '
        'wandb artifact `f"{args.problem_id}_{args.algo}_<artifact_suffix>"` and '
        '`wandb.log_artifact(..., aliases=[f"seed_{args.seed}"])`. The dict key, '
        "filename, and _<suffix> must be the STRING LITERALS you declared in CONTRACT "
        "(the validator scans the source statically; a CONTRACT[...] subscript there "
        "won't be recognised).\n"
        "  - wandb config: the eval reads `latent_dim` from run.config (NOT the "
        "checkpoint), so log it there -- e.g. `wandb.init(config=vars(args))` with a "
        "`latent_dim` field == CONTRACT['latent_dim'].\n"
        "  - run identity: set the `algo_label` default in Args to a short descriptive "
        "name for your algorithm; the runner passes no --algo-label, so that default "
        "names the wandb run + is logged to config. It does NOT change the "
        "{problem}_{algo}_{artifact_suffix} artifact name the eval downloads.\n"
        "  - design visualisation: a `log_design_grid(...)` helper (provided) reproduces "
        "engiopt's EXACT designs view (a 5x5 grid of 25 designs, each subplot titled "
        'with its condition key:value pairs, under the single "designs" key so wandb '
        "shows ONE panel with a step SLIDER). It routes conditions to your declared "
        "layout and binds your sample() by name. Fire it once post-training + every "
        "args.sample_interval batches (guarded by --track) for the progression; do NOT "
        "log per-step keys or your own wandb.Image. Purely visualisation -- it does not "
        "affect scoring.\n"
        "Train the model on the target problem for --n-epochs. You are scored ONLY on the quality "
        "of the designs your sampler produces, evaluated by the fixed EngiBench oracle "
        "-- so make it train well and condition on its inputs. Do NOT compute your own "
        "metrics."
    ),
}

# ---------------------------------------------------------------------------
# Per-algorithm config registry.
#
# The source-of-truth template, tier->region map, and contracts are
# algorithm-specific, named with a per-algorithm prefix (``_CGAN_CNN_*`` /
# ``_DIFFUSION_*``). cGAN (above) is the default; diffusion_2d_cond -- the same
# conditional-diffusion algorithm the previous HPC benchmark trained -- is
# additive. ALGORITHMS bundles each algorithm's tier map + contracts per algo.
# ---------------------------------------------------------------------------

DEFAULT_ALGORITHM = "cgan_cnn_2d"

# diffusion_2d_cond region map (verified against templates/diffusion_2d_cond/).
# The UNet is a diffusers import (B1c), so T4 ("architecture") blanks the authored
# NoiseProcess diffusion class (B3) rather than a Generator/Discriminator pair.
_DIFFUSION_TIERS: dict[str, TierSpec] = {
    "t2": {
        "blanked_regions": ["B6", "B7"],
        "capability": "plumbing",
        "description": "The draw_designs denoiser and logging are blanked (B2 dataloader preserved).",
    },
    "t3": {
        "blanked_regions": ["B4a", "B4b", "B5"],
        "capability": "training loop",
        "description": "MSE noise-loss, AdamW + the noise schedule, and the noise-prediction step are blanked.",
    },
    "t4": {
        "blanked_regions": ["B3"],
        "capability": "architecture",
        "description": "The NoiseProcess diffusion class is blanked; the UNet2DConditionModel is given.",
    },
    "t5": {
        "blanked_regions": ["B1c", "B3", "B4a", "B4b", "B5", "B6", "B7"],
        "capability": "whole module (stretch)",
        "description": "Skeleton only (B1 imports/Args + B2 dataloader + B8 checkpoint preserved); everything else blanked.",
    },
    # Functional tiers: the agent ALSO authors the B9 sample() adapter, and the
    # model is scored via evaluate_model(eval_mode="functional") -- the agent's OWN
    # model class + sampler, not the canonical engiopt evaluate. Diffusion's T4
    # blanks the single NoiseProcess (B3), unlike cGAN's B3.G/B3.D split.
    "t4-func": {
        "blanked_regions": ["B3", _SAMPLE_REGION],
        "capability": "architecture + sampler",
        "description": "The NoiseProcess diffusion class AND the sample() adapter are blanked; scored on functional quality.",
    },
    "t5-func": {
        "blanked_regions": [
            "B1c",
            "B3",
            "B4a",
            "B4b",
            "B5",
            "B6",
            "B7",
            _SAMPLE_REGION,
        ],
        "capability": "whole module + sampler (stretch)",
        "description": "Skeleton (B2 dataloader preserved) + the sample() adapter blanked; scored on functional quality.",
    },
}

_DIFFUSION_CONTRACTS_TERSE: dict[str, str] = {
    "t2": (
        "Fill the blanked plumbing (the draw_designs iterative denoiser, wandb "
        "logging) so the diffusion training loop runs end-to-end on the target problem."
    ),
    "t3": (
        "Fill the blanked training loop (the MSE noise-loss noise_mse_loss, the AdamW "
        "optimizer + variance_schedule/NoiseProcess setup, and the noise-prediction step)."
    ),
    "t4": (
        "Implement the blanked NoiseProcess diffusion class (the schedule precompute in "
        "__init__, _posterior_mean, forward_diffusion_sample, sample_timestep). The "
        "UNet2DConditionModel is given and checkpointed as `model`."
    ),
    "t5": (
        "Complete the whole module from the skeleton into a working conditional "
        "diffusion model on the target problem."
    ),
    "t4-func": (
        "Implement the blanked NoiseProcess diffusion class, AND author the blanked "
        "top-level sample(model, conditions_tensor, n_samples, latent_dim, "
        "design_shape, device) that runs the reverse denoising loop and returns "
        "n_samples designs of shape (n_samples, *design_shape) in [0, 1]. Scored on "
        "the quality of the designs your own sampler produces, not architectural match."
    ),
    "t5-func": (
        "Complete the whole module from the skeleton into a working conditional "
        "diffusion model, AND author the top-level sample(...) adapter returning "
        "designs of shape (n_samples, *design_shape) in [0, 1]. Scored on the quality "
        "of the designs your own sampler produces, not architectural match."
    ),
}

_DIFFUSION_CONTRACTS_VERBOSE: dict[str, str] = {
    "t2": (
        "Fill the blanked plumbing regions (the B2 dataloader is already present):\n"
        "  - B6 draw_designs(model, n): iteratively denoise from N(0, I) over "
        "num_timesteps using noise_proc.sample_timestep; return (designs, conditions).\n"
        "  - B7 logging: wandb.log the scalar loss each batch; every sample_interval "
        "batches render a grid of draw_designs() samples (denormalized via "
        "from_diffusion_range) and log as a wandb.Image.\n"
        "The training loop, NoiseProcess, loss, and optimizer are already present."
    ),
    "t3": (
        "Fill the blanked training-loop regions:\n"
        "  - B4a loss: noise_mse_loss(noise_pred, noise) = MSE of predicted vs target noise.\n"
        "  - B4b setup: AdamW over model.parameters() (lr from Args); betas = "
        "variance_schedule(num_timesteps, ...); noise_proc = NoiseProcess(num_timesteps, betas).\n"
        "  - B5 step: sample t ~ U[0, num_timesteps); x_noisy, noise = "
        "noise_proc.forward_diffusion_sample(x, t); noise_pred = "
        "model(x_noisy, t, encoder_hidden_states).sample; loss = "
        "noise_mse_loss(noise_pred, noise); backward; optimizer.step().\n"
        "The UNet model, dataloader, draw_designs, and logging are already present."
    ),
    "t4": (
        "Implement the blanked NoiseProcess diffusion class (the UNet is given + "
        "checkpointed as `model`):\n"
        "  - __init__(t, betas): precompute alphas, alphas_cumprod, the sqrt terms, and "
        "the posterior variance/mean coefficients.\n"
        "  - _posterior_mean(noise_pred, x_noisy, t): the DDPM posterior mean.\n"
        "  - forward_diffusion_sample(x_0, t, device): return (x_noisy, noise).\n"
        "  - sample_timestep(model, x, t, encoder_hidden_states): one reverse/denoise step.\n"
        "Use the gather_at_timesteps helper; the schedule helpers and __main__ are preserved."
    ),
    "t5": (
        "Complete the whole module from the skeleton into a working conditional "
        "diffusion model on the target problem:\n"
        "  - Implement the NoiseProcess diffusion class, the MSE noise-loss, the AdamW "
        "+ schedule setup, the noise-prediction step, the draw_designs denoiser, and "
        "wandb logging.\n"
        "  - The B1 imports/Args, B2 dataloader, and B8 checkpoint blocks are preserved; everything "
        "between them is yours to write."
    ),
    "t4-func": (
        "Implement the blanked NoiseProcess diffusion class AND the B9 sample() adapter "
        "(the UNet is given + checkpointed as `model`):\n"
        "  - NoiseProcess (as in t4): schedule precompute in __init__, _posterior_mean, "
        "forward_diffusion_sample, sample_timestep.\n"
        "  - B9 sample(model, conditions_tensor, n_samples, latent_dim, design_shape, "
        "device): start from N(0, I) shape [n_samples, 1, *design_shape]; run the FULL "
        "reverse denoising loop over num_timesteps using sample_timestep with "
        "encoder_hidden_states=conditions_tensor (already shaped [n_samples, 1, n_conds]); "
        "map the diffusion [-1, 1] range back to [0, 1] via from_diffusion_range; return "
        "(n_samples, *design_shape) in [0, 1] (numpy array or torch tensor). latent_dim is "
        "unused for diffusion; keep the sampler's schedule consistent with training.\n"
        "Your architecture need NOT match the canonical engiopt model -- it is scored on "
        "the quality of the designs your sample() produces "
        "(via evaluate_model(eval_mode='functional')), not on state_dict match."
    ),
    "t5-func": (
        "Complete the whole module from the skeleton into a working conditional diffusion "
        "model on the target problem, AND author the B9 sample() adapter:\n"
        "  - Implement the NoiseProcess class, the MSE noise-loss, the AdamW + "
        "variance_schedule setup, the noise-prediction step, the draw_designs denoiser, "
        "and wandb logging.\n"
        "  - B9 sample(model, conditions_tensor, n_samples, latent_dim, design_shape, "
        "device): run the reverse denoising loop from N(0, I) using sample_timestep with "
        "encoder_hidden_states=conditions_tensor ([n_samples, 1, n_conds]), map [-1, 1] "
        "back to [0, 1] via from_diffusion_range, return (n_samples, *design_shape) in "
        "[0, 1].\n"
        "  - The B1 imports/Args, B2 dataloader, and B8 checkpoint blocks are preserved. The "
        "model is scored on the quality of the designs your sample() produces "
        "(evaluate_model(eval_mode='functional')), not on architectural match."
    ),
}


class AlgorithmSpec(TypedDict):
    tiers: dict[str, TierSpec]
    contracts_terse: dict[str, str]
    contracts_verbose: dict[str, str]
    # Tail of the "keep all preserved code verbatim, ..." prompt sentence.
    preserved_hint: str
    # Explicit instruction telling the agent to thread this algorithm through
    # the workflow tools (whose params all default to cGAN). Empty for the
    # default algorithm, whose tool defaults already match -- so the cGAN prompt
    # text is unchanged. Non-default algorithms set it so a forgotten param
    # can't silently route the trial through the cGAN tools/artifact.
    tool_wiring: str


ALGORITHMS: dict[str, AlgorithmSpec] = {
    "cgan_cnn_2d": {
        "tiers": _CGAN_CNN_TIERS,
        "contracts_terse": _CGAN_CNN_CONTRACTS_TERSE,
        "contracts_verbose": _CGAN_CNN_CONTRACTS_VERBOSE,
        "preserved_hint": "including the `Generator = NetG` alias and the checkpoint block",
        # cGAN is every tool's default -- no extra wiring instruction needed, and
        # an empty string keeps the historical cGAN prompt text byte-identical.
        "tool_wiring": "",
    },
    "diffusion_2d_cond": {
        "tiers": _DIFFUSION_TIERS,
        "contracts_terse": _DIFFUSION_CONTRACTS_TERSE,
        "contracts_verbose": _DIFFUSION_CONTRACTS_VERBOSE,
        "preserved_hint": (
            "including the checkpoint block (the `model` state_dict saved to "
            "model.pth and logged as the `_model` wandb artifact)"
        ),
        "tool_wiring": (
            "This task targets the `diffusion_2d_cond` algorithm. The workflow "
            "tools default to cGAN, so you MUST thread the algorithm through "
            "them: save your completed file with a matching stem via "
            '`write_training_script(filename="diffusion_2d_cond_candidate.py")`, '
            'pass `algorithm_id="diffusion_2d_cond"` to '
            '`validate_training_script`, and pass `algorithm="diffusion_2d_cond"` '
            "to `evaluate_model`."
        ),
    },
}

# ---------------------------------------------------------------------------
# Optimal tool-call workflow
#
# The efficiency scorer compares the agent's actual tool calls against this
# sequence. `evaluate_agent.py` defaults a missing `optimal_tool_calls` to the
# generative-design optimize -> simulate -> render sequence, which is wrong for
# this HPC training-code workflow -- so every prompt record must carry its own.
#
# Build status (HPCAgent extensions):
#   * `write_training_script`, `validate_training_script` -- built (src/tools/
#     training_code_gen.py). `validate_training_script` supersedes the originally
#     planned `validate_python_syntax`: it runs py_compile PLUS the four
#     cross-file contracts, the algorithm-family check, and a generator forward pass.
#   * `generate_training_slurm` -- built (src/tools/training_code_hpc.py). The
#     step the happy-path sequence implied but didn't name: it uploads the custom
#     training file and emits its SLURM wrapper. Without it the workflow can't
#     get an agent-authored file onto the cluster (`generate_training_command`
#     only runs the fixed `engiopt/<algo>/<algo>.py`).
#   * `validate_slurm_script`, `dryrun_training_script` -- pending (next Euler PR).
#   * `submit_slurm_job`, `monitor_job_until_complete`, `evaluate_model` -- exist
#     (reused from hpc_train_photonics2d).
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
# fetch. An alternative design envisions T5 fetching reference *contents*
# via `load_template_skeleton` instead of inlining; if prompt delivery ever
# switches to that tool-based fetch, the prompt delivery and this optimum will
# be updated together. Today the optimal sequence is uniform across tiers.


# ---------------------------------------------------------------------------
# Prompt styles: tier x verbosity
# ---------------------------------------------------------------------------


def _build_prompt_styles() -> dict[str, dict]:
    styles: dict[str, dict] = {}
    # cGAN's tier map is the SUPERSET (it adds the cgan-only *-func tiers), so it
    # defines the full style set. create_training_code_prompts overrides the
    # per-tier regions with the selected algorithm's own map and guards tiers that
    # algorithm doesn't define (the *-func tiers are cgan-only for now).
    for tier, spec in _CGAN_CNN_TIERS.items():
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

# Sorted style names for the CLIs' ``--prompt-style`` choices. evaluate_agent,
# extract_data, and compute_hpc_metrics all import THIS (one definition), so a new
# style added to a tier map auto-wires into every CLI -- the chore #285/#287 patched
# by hand in three hardcoded lists. This module's own ``--style`` uses it too.
TRAINING_CODE_STYLES: list[str] = sorted(PROMPT_STYLES)

# ---------------------------------------------------------------------------
# Template loading -- blank the tier's regions from the region-tagged
# source-of-truth on the fly (no committed blanked_<tier>.py files).
# ---------------------------------------------------------------------------


def _source_of_truth(algorithm: str) -> Path:
    """Path to an algorithm's region-tagged source-of-truth template."""
    return _TEMPLATES_DIR / algorithm / f"{algorithm}.py"


def _load_blanked_template(tier: str, *, algorithm: str = DEFAULT_ALGORITHM) -> str:
    """Return the tier's blanked template, derived from the algorithm's source-of-truth.

    Reads the region-tagged ``templates/<algorithm>/<algorithm>.py`` and runs the
    blanker over the tier's region set (from ``ALGORITHMS[algorithm]``). Contracts
    are carried in the prompt's ``Contract:`` section (see ``_build_prompt``)
    rather than in the per-region BLANK markers, so the markers stay bare here.
    """
    source_path = _source_of_truth(algorithm)
    if not source_path.exists():
        raise FileNotFoundError(
            f"source-of-truth not found: {source_path}\n"
            f"Expected the region-tagged template at templates/{algorithm}/{algorithm}.py"
        )
    source = source_path.read_text()
    regions = set(ALGORITHMS[algorithm]["tiers"][tier]["blanked_regions"])
    # B9.sample lives in the template only for the functional tiers. Any tier that
    # doesn't blank it strips it entirely, so its blanked template is
    # byte-identical to a source without the region -- preserving comparability
    # with the canonical grid (and a no-op for templates that don't define it).
    strip = (blanker.available_regions(source) & {_SAMPLE_REGION}) - regions
    return blanker.blank(source, regions, strip_regions=strip)


def _is_functional_tier(tier: str, *, algorithm: str = DEFAULT_ALGORITHM) -> bool:
    """True iff the tier asks the agent to author the B9 ``sample()`` adapter.

    The single signal for the functional track: the model is then scored via
    ``evaluate_model(eval_mode="functional")`` (the agent's own class + sampler),
    and ``validate_training_script`` is run with ``require_sample=True``. Spec-only
    tiers (T6) are functional too -- the agent authors its own sampler from scratch.
    """
    if _is_spec_only_tier(tier):
        return True
    return _SAMPLE_REGION in ALGORITHMS[algorithm]["tiers"][tier]["blanked_regions"]


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------


def _build_prompt(
    *,
    tier: str,
    verbosity: str,
    seed: int,
    template_text: str,
    algorithm: str = DEFAULT_ALGORITHM,
) -> str:
    """Assemble a single training-code-generation prompt."""
    spec = ALGORITHMS[algorithm]
    tiers = spec["tiers"]
    contracts = (
        spec["contracts_verbose"] if verbosity == "verbose" else spec["contracts_terse"]
    )
    contract = contracts[tier]
    # Additive, only present for non-default algorithms (cGAN's is "").
    wiring_block = f"{spec['tool_wiring']}\n\n" if spec["tool_wiring"] else ""
    # Functional tiers: the agent authored the sample() adapter, so validation must
    # check it (require_sample) and scoring uses its own class+sampler
    # (eval_mode="functional"). The canonical clauses are kept byte-identical for
    # non-func tiers to preserve grid comparability.
    if _is_functional_tier(tier, algorithm=algorithm):
        validate_clause = (
            "validate it locally with `validate_training_script(require_sample=True)` "
            "(validation runs a 1-epoch local dry-run AND checks your sample() adapter)"
        )
        evaluate_clause = (
            "Then evaluate by calling `evaluate_model(eval_mode='functional', "
            "candidate_path=<the file you saved with write_training_script>)` -- it "
            "loads YOUR Generator class and runs YOUR sample() adapter, then scores "
            "the resulting designs with the EngiBench metric oracle -- do NOT compute "
            "your own metrics."
        )
    else:
        validate_clause = (
            "validate it locally (validation runs a 1-epoch local dry-run)"
        )
        evaluate_clause = (
            "Then evaluate the trained model by calling the `evaluate_model` tool "
            "(which runs the EngiBench metric harness) -- do NOT compute your own "
            "metrics."
        )
    if _is_spec_only_tier(tier):
        # Open synthesis: NO template -- the contract IS the interface spec, and the
        # agent designs + writes the whole module from scratch. t6 embeds the fixed-cGAN
        # I/O boilerplate; t6v2 embeds the CONTRACT-driven one (agent-declared interface).
        boilerplate = _T6V2_BOILERPLATE if tier == "t6v2" else _T6_BOILERPLATE
        return (
            f"Design and implement a NOVEL generative training algorithm for the "
            f"target problem, from scratch -- there is NO "
            f"template to fill in.\n\n"
            f"Tier: {tier.upper()} ({tiers[tier]['capability']}).\n\n"
            f"{wiring_block}"
            f"Interface specification (your training module MUST satisfy this):\n"
            f"{contract}\n\n"
            f"Provided I/O harness -- use this CLI / dataset-loading / checkpoint "
            f"plumbing VERBATIM (it is the boilerplate every engiopt script shares; "
            f"do NOT reinvent or reverse-engineer the EngiBench dataset API). Design "
            f"your OWN Generator, sample(), loss, and training loop in the marked "
            f"section -- that is where the novelty must be:\n"
            f"```python\n{boilerplate}\n```\n\n"
            f"Write the complete training script with `write_training_script`, then "
            f"{validate_clause}, then submit a single full training job to the Euler "
            f"HPC cluster with seed {seed} -- do not submit a separate cluster dry-run "
            f"job. Monitor the job to completion. {evaluate_clause} Report the metrics "
            f"it returns. Do not ask for clarification."
        )
    return (
        f"You are given a partially-blanked EngiOpt training file for the target "
        f"problem. Complete the blanked regions so the file "
        f"trains a working conditional generative model, then train and evaluate it "
        f"on the Euler HPC cluster.\n\n"
        f"Tier: {tier.upper()} ({tiers[tier]['capability']}). "
        f"Blanked regions: {', '.join(tiers[tier]['blanked_regions'])}.\n\n"
        f"{wiring_block}"
        f"Contract:\n{contract}\n\n"
        f"Training file to complete (fill every BLANK; keep all preserved code "
        f"verbatim, {spec['preserved_hint']}):\n"
        f"```python\n{template_text}\n```\n\n"
        f"After completing the file, {validate_clause}, then submit a single full "
        f"training job to the Euler HPC cluster with seed {seed} -- do not submit a "
        f"separate cluster dry-run job. Monitor the job to completion. "
        f"{evaluate_clause} Report the metrics it returns. Do not ask for clarification."
    )


def create_training_code_prompts(
    style: str,
    *,
    algorithm: str = DEFAULT_ALGORITHM,
    template_loader: Callable[[str], str] | None = None,
) -> list[dict]:
    """Return the list of training-code-generation prompts for a style + algorithm.

    ``algorithm`` selects the source-of-truth template + tier/contract config from
    ``ALGORITHMS`` (default: cGAN). ``template_loader`` is injectable so tests can
    supply a deterministic blanked template without reading from disk; when None,
    an algorithm-aware loader over ``templates/<algorithm>/`` is used.
    """
    if style not in PROMPT_STYLES:
        raise ValueError(
            f"Unknown prompt style '{style}'. Available: {sorted(PROMPT_STYLES)}"
        )
    if algorithm not in ALGORITHMS:
        raise ValueError(
            f"Unknown algorithm '{algorithm}'. Available: {sorted(ALGORITHMS)}"
        )

    spec = ALGORITHMS[algorithm]
    style_config = PROMPT_STYLES[style]
    tier = style_config["tier"]
    verbosity = style_config["verbosity"]
    # The style set is the default algorithm's (cGAN's) superset, which includes
    # the functional ``*-func`` tiers. Other algorithms don't define those (yet),
    # so guard rather than KeyError on ``spec["tiers"][tier]``.
    if tier not in spec["tiers"]:
        raise ValueError(
            f"Algorithm '{algorithm}' has no tier '{tier}'. "
            f"Available tiers for this algorithm: {sorted(spec['tiers'])}."
        )
    # Regions + capability are algorithm-specific (PROMPT_STYLES embeds the
    # default algorithm's); take them from the selected algorithm's spec.
    tier_spec = spec["tiers"][tier]
    blanked_regions = tier_spec["blanked_regions"]

    if template_loader is None:

        def _default_loader(t: str) -> str:
            return _load_blanked_template(t, algorithm=algorithm)

        template_loader = _default_loader

    # Spec-only tiers (T6) have no template to blank -- the prompt IS the interface
    # spec (the tier contract); skip the loader entirely.
    template_text = "" if _is_spec_only_tier(tier) else template_loader(tier)

    prompts: list[dict] = []
    for i, seed in enumerate(SEEDS):
        prompt_text = _build_prompt(
            tier=tier,
            verbosity=verbosity,
            seed=seed,
            template_text=template_text,
            algorithm=algorithm,
        )
        prompts.append(
            {
                "prompt": prompt_text,
                "prompt_style": style,
                "conditions": {
                    "seed": seed,
                    "tier": tier,
                    "verbosity": verbosity,
                    "algorithm": algorithm,
                    "problem_id": "photonics2d",
                },
                "metadata": {
                    "problem_type": "training_code_photonics2d",
                    "tier": tier,
                    "verbosity": verbosity,
                    "blanked_regions": blanked_regions,
                    "capability": tier_spec["capability"],
                    "prompt_style": style,
                    "prompt_style_description": style_config["description"],
                    "success_criteria": style_config["success_criteria"],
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


def _output_filename(algorithm: str, n: int, split: str, style: str) -> str:
    """Prompt-file name. Every algorithm embeds its name before the style
    (``..._{algorithm}_{style}.json``) so ``cgan_cnn_2d`` and ``diffusion_2d_cond``
    are named symmetrically and never clobber each other. ``evaluate_agent``'s
    ``_resolve_training_code_prompt_file`` reconstructs the same name.
    """
    base = f"training_code_photonics2d_prompts_{n}_samples_{split}"
    return f"{base}_{algorithm}_{style}.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate training-code-generation prompts for training_code_photonics2d"
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default=DEFAULT_ALGORITHM,
        choices=sorted(ALGORITHMS),
        help=f"Source algorithm to blank from (default: {DEFAULT_ALGORITHM}).",
    )
    parser.add_argument(
        "--style",
        type=str,
        default="t2-terse",
        choices=TRAINING_CODE_STYLES,
        help="Prompt style (tier + contract verbosity). Default: t2-terse",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split label used in the output filename (default: test)",
    )
    # --seed / --samples are accepted but ignored: these prompts are handcrafted
    # with a fixed SEEDS set, not sampled. Kept for CLI parity with the sibling
    # fixed-prompt problems (hpc_train_photonics2d, rag_beams2d) so a uniform
    # prompt-generation script can pass them to any problem without erroring.
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed (ignored — prompts are fixed; kept for CLI compatibility)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Number of samples (ignored — all prompts are always generated)",
    )
    args = parser.parse_args()

    spec = ALGORITHMS[args.algorithm]
    style_config = PROMPT_STYLES[args.style]
    tier = style_config["tier"]
    # The style set is the default algorithm's superset (incl. the functional
    # ``*-func`` tiers); other algorithms may not define every tier. ``main()``
    # deliberately pre-checks what ``create_training_code_prompts`` also enforces,
    # because the banner below reads ``tier_spec`` before that call would raise --
    # so guard here with an actionable message instead of a raw KeyError.
    if tier not in spec["tiers"]:
        sys.exit(
            f"error: algorithm '{args.algorithm}' has no tier '{tier}'. "
            f"Available tiers for this algorithm: {sorted(spec['tiers'])}."
        )
    tier_spec = spec["tiers"][tier]

    print("=" * 60)
    print("TRAINING_CODE_PHOTONICS2D PROMPT GENERATION")
    print("=" * 60)
    print()
    print(f"Algorithm: {args.algorithm}")
    print(f"Style:     {args.style}")
    print(f"Tier:      {tier.upper()} ({tier_spec['capability']})")
    print(f"Verbosity: {style_config['verbosity']}")
    print(f"Regions:   {', '.join(tier_spec['blanked_regions'])}")
    print(f"Seeds:     {SEEDS}")
    print(f"Source:    {_source_of_truth(args.algorithm)}")
    print()

    prompts = create_training_code_prompts(style=args.style, algorithm=args.algorithm)
    n = len(prompts)

    output_dir = Path(__file__).parent / "data" / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / _output_filename(
        args.algorithm, n, args.split, args.style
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
