# `cgan_cnn_2d` template

Source-of-truth template for the `cgan_cnn_2d` algorithm of the
`training_code_photonics2d` benchmark (this problem runs the cGAN algorithm only,
so unlike `training_code_beams2d` there is no sibling `diffusion_2d_cond/`
template here). The capability-ladder tiers all blank from this single file, so
adding or changing a tier is "pick a region set" rather than "hand-author another
blanked file".

## Contents

| File | What it is |
|------|------------|
| `cgan_cnn_2d.py` | the rename map (below) applied to `engiopt/cgan_cnn_2d/cgan_cnn_2d.py`, then tagged with `# REGION <id>` / `# END <id>` markers |

That's the only file here. Per-tier blanked files are **not** committed: the AST
blanker (`benchmarks/shared/blanker.py`) derives each tier's blanked template on the fly from
the tagged source (so `# REGION <id>` blocks become `# BLANK <id>` markers), and
`generate_prompts.py` embeds the result inline in the prompt. The eval companion
is the installed `engiopt.cgan_cnn_2d.evaluate_cgan_cnn_2d` (no local copy);
`model_quality` is GRADED in [0, 1] against the per-seed reference MMD:
`training_code_scorer.py::_baseline_mmd` reads the `mmd` column of
`../../data/baseline/{algorithm}_seed{seed}_metrics.csv` and scores
`clip(baseline_mmd / agent_mmd, 0, 1)`. A missing baseline row makes the trial
UNSCORABLE (`model_quality_score=None`, `training_code_score=None`, reason
`no_committed_baseline`), not a free 1.0.

## Rename map

The source is renamed before tagging so a model can't recall and reproduce the
verbatim upstream source instead of solving the tier. For T2-T4 the rename is
paired across both the training and eval files (both import the renamed symbols).
For T5, where the eval harness must stay untouched, the training file additionally
keeps a trailing `Generator = NetG` alias so the eval companion's
`from <module> import Generator` still resolves.

| Original | Renamed |
|----------|---------|
| `generator` / `Generator` | `net_g` / `NetG` |
| `discriminator` / `Discriminator` | `net_d` / `NetD` |
| `adversarial_loss` | `crit_adv` |
| `optimizer_g` / `optimizer_d` | `opt_g` / `opt_d` |
| `dataloader` | `loader` |
| `sample_designs` | `draw_batch` |

A `Generator = NetG` alias is kept at module bottom so the eval companion's
`from <module> import Generator` keeps resolving (one of the four cross-file
contracts `contract_validator.py` enforces; the others are the constructor
signature, the `ckpt["generator"]` checkpoint key, and the
`{problem_id}_cgan_cnn_2d_generator` wandb artifact name). The renamed pairs
follow the internal rename convention below.

## Structural regions

Only the blank-able spans carry `# REGION <id>` markers; the surrounding
imports/Args dataclass, the `__main__` prelude (argparse, `wandb.init`, seeding,
device), and the checkpoint block (`torch.save` of the final generator + wandb
artifact log) are always preserved and are not tagged.

| Region | Name | Contents |
|--------|------|----------|
| B1c | Model init | `NetG` / `NetD` instantiation + `.to(device)` |
| B2 | Dataloader | EngiBench dataset → torch DataLoader (preserved by every tier) |
| B3.G.init | `NetG.__init__` body | generator layer construction |
| B3.G.forward | `NetG.forward` body | generator forward pass |
| B3.D.init | `NetD.__init__` body | discriminator layer construction |
| B3.D.forward | `NetD.forward` body | discriminator forward pass |
| B4a | Loss | `crit_adv = BCELoss()` |
| B4b | Optimizers | two Adam optimizers |
| B5 | Training step | inner G/D loop (forward, loss, backward, step) |
| B6 | Sampling | `draw_batch` helper used by visualisation |
| B7 | Logging & viz | wandb scalar/image logging |
| B9.sample | Functional sampler | top-level `sample(...)` adapter (functional tiers only) |

The `NetG` / `NetD` classes (informally B3.G / B3.D) are tagged at the
method-body level so the T4 ("architecture") tier keeps the class + method
signatures and shape-contract docstrings and blanks only the bodies. `B9.sample`
is the top-level `sample(model, conditions_tensor, n_samples, latent_dim,
design_shape, device)` adapter; it lives in the template only for the functional
(`*-func`) tiers and is stripped entirely from any tier that doesn't blank it, so
non-functional tiers stay byte-identical to a source without it. The tier→region
map lives in `generate_prompts.py`'s `_CGAN_CNN_TIERS`:

| Tier | Capability | Blanked regions |
|------|------------|-----------------|
| t2 | plumbing | B6, B7 |
| t3 | training loop | B4a, B4b, B5 |
| t4 | architecture | B3.G.init, B3.G.forward, B3.D.init, B3.D.forward |
| t4-func | architecture + sampler | B3.G.init, B3.G.forward, B3.D.init, B3.D.forward, B9.sample |
| t5 | whole module (stretch) | B1c, B3.G.*, B3.D.*, B4a, B4b, B5, B6, B7 |
| t5-func | whole module + sampler (stretch) | B1c, B3.G.*, B3.D.*, B4a, B4b, B5, B6, B7, B9.sample |
| t6 | novel algorithm (open synthesis) | none — spec-only, no template, functionally scored |
| t6v2 | novel algorithm + self-declared interface | none — spec-only; agent declares a top-level `CONTRACT` dict |

The `*-func` tiers additionally have the agent author the `B9.sample` adapter and
score the model via `evaluate_model(eval_mode="functional")` (the agent's own
class + sampler against the fixed EngiBench metric oracle) rather than canonical
state_dict reproduction. `t6` and `t6v2` have no template at all: the agent
authors a novel generative algorithm from an interface spec. `t6` targets the
fixed cGAN interface; `t6v2` has the agent declare its OWN interface via a
top-level `CONTRACT = {...}` literal dict (family, model class, conditioning
layout, checkpoint convention, `sample()` signature) that the eval reads back.

## Skeleton-layout rule

The blanker's preserved/blanked split keeps:

- `NetG`, `NetD`, and the `Generator = NetG` alias at **module top level**.
- argparse / training body / the checkpoint block **inside**
  `if __name__ == "__main__":`.

This makes every blanked file importable without side effects, which the
cross-file contracts (enforced by `contract_validator.py`) assume — the validator
imports the module to check the constructor signature and symbol names. Putting
the checkpoint block at module top level would run `torch.save` / wandb calls on
import and make every candidate unimportable, so it stays guarded under
`__main__`.
