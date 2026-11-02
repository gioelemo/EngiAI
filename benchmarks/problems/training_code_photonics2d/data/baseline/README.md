# Training-code baselines — photonics2d

> **Committed baselines are Photonics2D v1, seeds 1-5** (generated 2026-09-26;
> see [Current CSVs](#current-csvs-seeds-1-5-2026-09-26)). The earlier CSVs were
> produced against Photonics2D **v0** (3 conditions, the `..._v0` dataset) and are
> not comparable to a v1-trained model (6 declared conditions, the `..._v1`
> dataset), so they stay retired in [`engibench-v0/`](engibench-v0/), out of the
> scorer's lookup path. Seeds 6-10 have no v1 baseline, so a run on them is still
> refused at preflight. `training_code_beams2d` is unaffected -- Beams2D was
> already on v1.


Per-seed reference metric CSVs (`{algorithm}_seed{seed}_metrics.csv`) used to
**grade** an agent-authored model's design quality on Photonics2D. The
training-code scorer
(`benchmarks/shared/scorers/training_code_scorer.py::_baseline_mmd`) reads the
`mmd` column of the file for the trial's `(algorithm, seed)` from THIS directory
and grades `model_quality = clip(baseline_mmd / agent_mmd, 0, 1)`. A missing file
makes that trial **UNSCORABLE** -- `model_quality_score` and
`training_code_score` both `None`, reason `no_committed_baseline` -- so every
graded seed needs its file present here.

`evaluate_agent.py` preflights this before a run and aborts on a gap, and the
plot/table scripts refuse to average a cell containing an unscorable trial. To
score a run that legitimately has no baseline (a smoke test), set
`ENGIAI_ALLOW_UNGRADED_QUALITY=1`; it restores the old ungraded 1.0 and must not
be used for a published number. Committing a missing baseline and rescoring is
the real fix -- scoring is pure over the recorded messages, so no re-run is
needed.

Photonics runs the **cGAN algorithm only** (`cgan_cnn_2d`); there is no diffusion
baseline here (unlike `training_code_beams2d`).

CSV schema (single row per seed):
`iog,cog,fog,mmd,dpp,viol,seed,problem_id,model_id,n_samples,sigma`
Fixed metric config: `n_samples = 50`, `sigma = 10.0` (must match beams2d's
committed baseline for a fair cross-problem comparison; enforced by
`generate_baselines.sh`).

## Provenance (why these are *not* the official EngiOpt artifacts)

Like the beams2d training-code baselines, these come from a **fresh retrain at
100 epochs in a clean WandB project** (`gioelemo-ethz/engiopt-clean-100`) — not
the official `engibench/engiopt` models. Crucially the retrain runs on the **same
Euler GPU infra** as the agent grid, so the per-seed `baseline_mmd / agent_mmd`
grade is not confounded by hardware (a Mac-trained baseline vs Euler-trained agent
trials would bias the ratio).

The retrain runs the **in-repo reference template**
(`templates/cgan_cnn_2d/cgan_cnn_2d.py`), not engiopt's own training script.
Since EngiOpt PR #75 that script publishes checkpoints to HuggingFace and logs no
W&B artifact, so nothing it produces is resolvable by the
`photonics2d_cgan_cnn_2d_generator:seed_{SEED}` name the evaluation reads. The
template is also the code agents are shown and graded against, so the baseline is
exactly "what the reference implementation scores".

### Current CSVs (seeds 1-5, 2026-09-26)

| | |
|---|---|
| Trained | Euler SLURM array `15262938`, `rtx_4090`, 100 epochs, template at EngiAI `fbfea35` |
| Cluster env | engibench `dbd753b4` (photonics2d **v1**, `IDEALLab/photonics_2d_120_120_v1`), engiopt `7a98ba52` |
| Artifacts | `photonics2d_cgan_cnn_2d_generator` `v10`-`v14` in `gioelemo-ethz/engiopt-clean-100` (seed 1 `v14`, 2 `v12`, 3 `v11`, 4 `v10`, 5 `v13`) |
| Evaluated | locally on **MPS** by `generate_baselines.sh` (MMD-only twin, see below), same engibench/engiopt pins |

`iog`, `cog`, `fog` and `viol` are blank by design: `generate_baselines.sh` uses
`src/tools/evaluate_cgan_mmd_only.py`, which skips the ~80 min/seed photonics
solve because the scorer grades on `mmd` alone. Re-score on MPS: as with beams2d,
CPU sampling draws `z` from a different RNG stream and lands slightly off.

The v0-era models are still in the same W&B collections as `v0`-`v9`; only the
`seed_1`-`seed_5` aliases moved. `seed_6`-`seed_10` still point at v0 models, which
is why those seeds have no baseline here.

**The prompts changed with the v1 fix, too.** The template now conditions only on
the conditions that are dataset columns (the `cond_keys` filter). Those lines sit
outside every blanked region, and B2, which uses them, is shown in every fill tier;
the t6/t6v2 skeleton and description say the same. So every photonics2d prompt,
t2 through t6v2, differs from the ones the 2026-07-29 grid ran on. Do not compare
runs across that change.

## Regenerating the baseline (two steps)

Both steps require a GPU host + `wandb login`. The template default is already
100 epochs; `--n-epochs 100` stays explicit so the baseline cannot drift if that
changes, and matches the grid (`TRAINING_CODE_EPOCHS` / the tool default).

**Step 1 — retrain the reference on Euler (GPU).** Uploads a
`photonics2d_cgan_cnn_2d_generator:seed_{SEED}` artifact per seed (plus the
matching `_discriminator`) to `engiopt-clean-100`. Submit the array job from this
directory:

```bash
sbatch retrain_cgan_baseline.slurm     # SLURM array 1-5, 100 epochs, rtx_4090
```

(Or, on any GPU host, run the plain loop that the array job wraps, from the repo
root:)

```bash
for SEED in 1 2 3 4 5; do
  python benchmarks/problems/training_code_photonics2d/templates/cgan_cnn_2d/cgan_cnn_2d.py \
    --problem-id photonics2d --seed "$SEED" --n-epochs 100 \
    --track --save-model \
    --wandb-project engiopt-clean-100 --wandb-entity gioelemo-ethz
done
```

**Step 2 — evaluate the retrained artifacts into this directory.** Also run this
from here (the script `cd`s to the repo root itself, so the invocation directory
doesn't matter):

```bash
./generate_baselines.sh --parallel 4
```

This writes `cgan_cnn_2d_seed{1..5}_metrics.csv` here. Commit them.

Flags (all optional): `--problem-id` (default `photonics2d`), `--algorithm`
(default `cgan_cnn_2d`), `--seeds "1 2 3 4 5"`, `--wandb-project`,
`--wandb-entity`, `--parallel N`.

## Verify

```bash
head -2 cgan_cnn_2d_seed1_metrics.csv     # from this directory
```

Expect one data row with `problem_id = photonics2d`, `model_id = cgan_cnn_2d`,
`n_samples = 50`, `sigma = 10.0`, and a positive `mmd`. Then a photonics trial's
`model_quality` grades against it (non-null `baseline_mmd`,
`model_quality_graded = True`).
