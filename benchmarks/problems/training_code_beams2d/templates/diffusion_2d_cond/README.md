# `diffusion_2d_cond` template

Source-of-truth template for the `diffusion_2d_cond` algorithm of the
`training_code_beams2d` benchmark — the conditional-diffusion model the previous
HPC benchmark trained (see `../cgan_cnn_2d/` for the default cGAN one). Same
capability ladder, same on-the-fly AST blanking; this README documents what's
specific to the diffusion instance.

## Contents

| File | What it is |
|------|------------|
| `diffusion_2d_cond.py` | the rename map (below) applied to engiopt's pre-PR #75 `engiopt/diffusion_2d_cond/diffusion_2d_cond.py` (now `engiopt/generators/diffusion_2d_cond/diffusion_2d_cond.py`, which publishes to HuggingFace instead of logging a W&B artifact), then tagged with `# REGION <id>` / `# END <id>` markers |

As with cGAN, per-tier blanked files are **not** committed — the blanker
(`benchmarks/shared/blanker.py`) derives them on the fly. Canonical evaluation is
the installed `python -m engiopt.evaluate`, whose `Diffusion2DCond` adapter
(`engiopt/generators/diffusion_2d_cond/adapter.py`) rebuilds the UNet and loads
the W&B checkpoint `evaluate_model` stages for it; before EngiOpt PR #75 it was
the per-algorithm "eval companion"
`engiopt.diffusion_2d_cond.evaluate_diffusion_2d_cond`, since deleted.

## What's different from cGAN

The trained model is **`UNet2DConditionModel`, imported from the `diffusers`
library** — not an authored class. So:

- It is **not** renamed (it's a library symbol, and it's the cross-file contract
  anchor). Contamination control instead renames the *authored* diffusion
  helpers (below).
- The T4 ("architecture") tier blanks the authored **`NoiseProcess`** class (the
  forward/reverse noise math) — a *single* B3 region — rather than splitting B3
  into two model classes the way cGAN does (`B3.G` / `B3.D` for NetG/NetD). The
  UNet itself is instantiated in B1c.

## Rename map

The authored symbols are renamed before tagging so a model can't recall
the verbatim upstream source (the `diffusers` `UNet2DConditionModel` import and
the `Args` dataclass name are preserved as contract anchors).

| Original | Renamed |
|----------|---------|
| `DiffusionSampler` | `NoiseProcess` |
| `beta_schedule` | `variance_schedule` |
| `get_index_from_list` | `gather_at_timesteps` |
| `get_design_bounds` | `compute_design_bounds` |
| `normalize_designs_to_diffusion_range` | `to_diffusion_range` |
| `denormalize_designs_from_diffusion_range` | `from_diffusion_range` |

## Cross-file contracts (enforced by `contract_validator.py`)

| Contract | Value |
|----------|-------|
| primary class | `UNet2DConditionModel` (`diffusers`) |
| constructor | the diffusers UNet signature |
| checkpoint key | `ckpt["model"]` |
| wandb artifact | `{problem_id}_diffusion_2d_cond_model`, alias `seed_{seed}` |
| family | `diffusion` |

These are captured in `benchmarks/shared/algorithm_contracts.py`'s `OVERRIDES`
entry (the model-type is `model` but the class is `UNet2DConditionModel`, which
engiopt's adapter doesn't name — it imports `DiffusionSampler` from the training
module — so it's set explicitly).

## Structural regions

| Region | Name | Contents |
|--------|------|----------|
| B1a | Imports & Args | dataclass of hyperparameters + `diffusers` import |
| B1b | `__main__` prelude | argparse, wandb.init, seeding, device |
| B1c | Model init | `UNet2DConditionModel(...)` instantiation + `.to(device)` |
| B2 | Dataloader | EngiBench dataset → torch DataLoader, normalized to `[-1, 1]` via `to_diffusion_range` |
| B3 | Noise process | the authored `NoiseProcess` class (forward/reverse diffusion math) |
| B4a | Loss | MSE noise-prediction loss |
| B4b | Optimizers | AdamW + LR schedule + `NoiseProcess` init |
| B5 | Training step | sample timestep, add noise, predict noise, backward, step |
| B6 | Sampling | `draw_designs` iterative denoiser |
| B7 | Logging & viz | wandb scalar/image logging |
| B8 | Checkpoint | `torch.save({"model": ...}, "model.pth")` + `_model` wandb artifact |
| B9 | `sample()` adapter | module-scope reverse-denoising sampler for functional eval; present ONLY in the `*-func` tiers (stripped otherwise) |

B1a (imports/Args) and B8 (checkpoint) are never blanked. B9 (`sample()`) is
present only in the functional tiers and stripped for the others, so the fill
tiers' blanked templates are byte-identical to a source without it. The
tier→region map lives in `generate_prompts.py`'s `_DIFFUSION_TIERS` (t2: B6/B7;
t3: B4a/B4b/B5; t4: B3; t5: B1c/B3/B4a/B4b/B5/B6/B7 — B1a, B2 and B8 are always
preserved; the `*-func` tiers add `B9.sample`).
