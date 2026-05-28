# `cgan_cnn_2d` templates

Static benchmark artifacts for the `training_code_beams2d` problem. The tiers
of the capability ladder (extension_report.pdf §2-3) all blank from a single
source-of-truth file so that adding or changing a tier is "pick a region set"
rather than "hand-author another blanked file".

## Planned contents (Week-3 deliverables)

| File | Status | Produced by |
|------|--------|-------------|
| `cgan_cnn_2d.py` | TODO | rename map applied to `engiopt/cgan_cnn_2d/cgan_cnn_2d.py`, then tagged with `# REGION X` / `# END X` markers |
| `evaluate_cgan_cnn_2d.py` | TODO | rename map applied to engiopt's eval companion |
| `baseline_metrics.json` | TODO | cached MMD/DPP/RVC/IOG/COG/FOG from the baseline cGAN run, for `model_quality_score` normalization |
| `blanked_t2.py` | TODO | AST blanker, regions B2/B6/B7 |
| `blanked_t3.py` | TODO | AST blanker, regions B4a/B4b/B5 |
| `blanked_t4.py` | TODO | AST blanker, region B3 |
| `blanked_t5.py` | TODO | AST blanker, preserving B1a (imports/Args) + B1b (`__main__` prelude) + B8; B1c model-init is blanked (it depends on the agent-written B3 classes) |

`generate_prompts.py` reads `blanked_<tier>.py` from this directory. Until the
blanker lands it falls back to a clearly-marked placeholder and prints a
warning, so the generator is runnable today (with placeholder prompts).

## Rename map (extension_report.pdf §6, validated by the DCGAN feasibility spike)

The runtime file is renamed before blanking so frontier models can't recall the
verbatim upstream source. Option A′ (paired rename in both the training and
eval files) for T2-T4; Option A″ (keep a trailing `Generator = NetG` alias) for
T5 where the eval harness must stay untouched.

| Original | Renamed |
|----------|---------|
| `generator` / `Generator` | `net_g` / `NetG` |
| `discriminator` / `Discriminator` | `net_d` / `NetD` |
| `adversarial_loss` | `crit_adv` |
| `optimizer_g` / `optimizer_d` | `opt_g` / `opt_d` |
| `dataloader` | `loader` |
| `sample_designs` | `draw_batch` |

A `Generator = NetG` alias is kept at module bottom so the eval companion's
`from <module> import Generator` keeps resolving (the cross-file contract the
`contract_validator.py` in this package enforces).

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

## Skeleton-layout rule (from the DCGAN feasibility spike)

When the Week-3 blanker emits per-tier files, the preserved/blanked split must
keep:

- `NetG`, `NetD`, and the `Generator = NetG` alias at **module top level**.
- argparse / training body / the B8 checkpoint block **inside**
  `if __name__ == "__main__":`.

This makes every blanked file importable without side effects, which the §4
cross-file contract (and `contract_validator.py`) assumes. The spike found that
putting B8 at module top level made all candidates unimportable.
