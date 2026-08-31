# Training-code baselines — photonics2d

> **Stale as of the engibench 217394232 pin.** These CSVs were produced against
> Photonics2D **v0**, whose `conditions` had three fields (lambda1, lambda2,
> blur_radius). The repo now uses **v1**, which reports six -- the same three
> plus `num_elems_x`, `num_elems_y` and `num_optimization_steps` -- so
> `n_conds` is 6 and any newly trained model takes a wider conditioning vector.
> Grading a v1-trained agent model against these v0 baselines compares models
> with different conditioning, so the ratio is not meaningful. They are kept
> because they back the submitted paper's Photonics2D numbers (recoverable via
> the submission tag); regenerate them before scoring any new Photonics2D
> training-code run.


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

## Regenerating the baseline (two steps)

Both steps require a GPU host + `wandb login`. The training default is 200
epochs, so `--n-epochs 100` is pinned to match the grid (`TRAINING_CODE_EPOCHS` /
the tool default).

**Step 1 — retrain the reference on Euler (GPU).** Uploads a
`photonics2d_cgan_cnn_2d_generator:seed_{SEED}` artifact per seed (plus the
matching `_discriminator`) to `engiopt-clean-100`. Submit the array job from this
directory:

```bash
sbatch retrain_cgan_baseline.slurm     # SLURM array 1-5, 100 epochs, rtx_4090
```

(Or, on any GPU host, run the plain loop that the array job wraps:)

```bash
for SEED in 1 2 3 4 5; do
  python -m engiopt.cgan_cnn_2d.cgan_cnn_2d \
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
