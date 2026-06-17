# `cgan_cnn_2d` template

Source-of-truth template for the `cgan_cnn_2d` algorithm of the
`training_code_beams2d` benchmark (the default algorithm; see
`../diffusion_2d_cond/` for the conditional-diffusion one). The capability-ladder
tiers (extension_report.pdf §2-3) all blank from this single file, so adding or
changing a tier is "pick a region set" rather than "hand-author another blanked
file".

## Contents

| File | What it is |
|------|------------|
| `cgan_cnn_2d.py` | the rename map (below) applied to `engiopt/cgan_cnn_2d/cgan_cnn_2d.py`, then tagged with `# REGION <id>` / `# END <id>` markers |

That's the only file here. Per-tier blanked files are **not** committed: the AST
blanker (`../../blanker.py`) derives each tier's blanked template on the fly from
the tagged source (so `# REGION <id>` blocks become `# BLANK <id>` markers), and
`generate_prompts.py` embeds the result inline in the prompt. The eval companion
is the installed `engiopt.cgan_cnn_2d.evaluate_cgan_cnn_2d` (no local copy);
`model_quality` is a binary "evaluate_model succeeded" check, so no
`baseline_metrics.json` is needed (value-vs-baseline calibration is a possible
later refinement noted in `training_code_scorer.py`).

## Rename map (extension_report.pdf §6, validated by the DCGAN feasibility spike)

The source is renamed before tagging so frontier models can't recall the
verbatim upstream source. Option A′ (paired rename in both the training and eval
files) for T2-T4; Option A″ (keep a trailing `Generator = NetG` alias) for T5
where the eval harness must stay untouched.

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
`{problem_id}_cgan_cnn_2d_generator` wandb artifact name).

## Structural regions B1-B8 (extension_report.pdf §3)

| Region | Name | Contents |
|--------|------|----------|
| B1a | Imports & Args | dataclass of hyperparameters |
| B1b | `__main__` prelude | argparse, wandb.init, seeding, device |
| B1c | Model init | NetG / NetD instantiation + `.to(device)` |
| B2 | Dataloader | EngiBench dataset → torch DataLoader |
| B3 | Model classes | `NetG` (B3.G) and `NetD` (B3.D) `nn.Module`s |
| B4a | Loss | `crit_adv = BCELoss()` |
| B4b | Optimizers | two Adam optimizers |
| B5 | Training step | inner G/D loop (forward, loss, backward, step) |
| B6 | Sampling | `draw_batch` helper used by visualisation |
| B7 | Logging & viz | wandb scalar/image logging |
| B8 | Checkpoint | `torch.save` of final generator + wandb artifact log |

B3 is tagged at the method-body level (`B3.G.init` / `B3.G.forward` /
`B3.D.init` / `B3.D.forward`) so the T4 ("architecture") tier keeps the class +
method signatures and shape-contract docstrings and blanks only the bodies.
The tier→region map lives in `generate_prompts.py`'s `_CGAN_CNN_TIERS`.

## Skeleton-layout rule (from the DCGAN feasibility spike)

The blanker's preserved/blanked split keeps:

- `NetG`, `NetD`, and the `Generator = NetG` alias at **module top level**.
- argparse / training body / the B8 checkpoint block **inside**
  `if __name__ == "__main__":`.

This makes every blanked file importable without side effects, which the §4
cross-file contract (and `contract_validator.py`) assumes. The spike found that
putting B8 at module top level made all candidates unimportable.
