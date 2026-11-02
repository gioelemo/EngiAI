# Training-code baselines

Per-seed reference metric CSVs (`{algorithm}_seed{seed}_metrics.csv`) used to
**grade** an agent-authored model's design quality. The training-code scorer
(`benchmarks/shared/scorers/training_code_scorer.py::_baseline_mmd`) reads the
`mmd` column of the file for the trial's `(algorithm, seed)` and grades
`model_quality = clip(baseline_mmd / agent_mmd, 0, 1)`. A missing file makes that
trial **UNSCORABLE** -- `model_quality_score` and `training_code_score` both
`None`, reason `no_committed_baseline` -- so every graded algorithm needs its
seeds present here.

## These reproduce exactly — on MPS

These CSVs were computed on **MPS**, and the current evaluator reproduces them
bit-for-bit there. `tests/test_benchmarks/test_baseline_reproduction.py` asserts
it for seeds 1-5 (slow-marked; skipped without MPS and a W&B session).

On CPU the same checkpoints give an MMD about **0.07% away** — small against the
0.035..0.588 spread across seeds, but not zero. The cause is structural, so it
will not go away: a network is built on CPU and moved to the device, so
construction draws from the CPU RNG while `z = th.randn(..., device=mps)` draws
from the MPS stream. Those streams are independent, so on MPS nothing done
CPU-side before sampling can perturb `z`; on CPU both share one stream and
ordering changes the draw.

This is why EngiOpt PR #75's re-seed inside `Generator.sample()` — which really
does change `z` on CPU — is **inert on the device these baselines were made
with**. Verified across seeds 1-5 at delta exactly 0 when the engiopt evaluation
layer was adopted.

Practical consequence: **re-score on MPS**, or expect a small mismatch that is
device drift rather than a stale baseline. A CPU run is not evidence that these
CSVs have gone bad.

`evaluate_agent.py` preflights this before a run and aborts on a gap, and the
plot/table scripts refuse to average a cell containing an unscorable trial. To
score a run that legitimately has no baseline (a smoke test), set
`ENGIAI_ALLOW_UNGRADED_QUALITY=1`; it restores the old ungraded 1.0 and must not
be used for a published number. Committing a missing baseline and rescoring is
the real fix -- scoring is a pure function of the recorded messages, so no
re-run or retraining is needed.

CSV schema (single row per seed):
`iog,cog,fog,mmd,dpp,viol,seed,problem_id,model_id,n_samples,sigma`
Fixed metric config: `n_samples = 50`, `sigma = 10.0` (must match across
algorithms for a fair comparison; enforced by `generate_baselines.sh`).

## Provenance (why these are *not* the official EngiOpt artifacts)

Unlike the HPC-train baselines (which evaluate the OFFICIAL published models
under `engibench/engiopt`), the training-code baselines come from a **fresh
retrain at 100 epochs in a clean WandB project** (`gioelemo-ethz/engiopt-clean-100`).
The committed cGAN baselines were produced this way. To keep the
cGAN-vs-diffusion comparison provenance-matched, the diffusion baseline is
retrained the same way — **not** copied from `hpc_train_beams2d` and **not**
pulled from the official project.

## Regenerating a baseline (two steps)

Both steps require a GPU host + `wandb login`. The template default is already
100 epochs; `--n-epochs 100` stays explicit so the baseline cannot drift if that
changes.

**Step 1 — retrain the reference in the clean project (GPU).** Uploads a
`beams2d_{algorithm}_*` model artifact per seed to `engiopt-clean-100`. On Euler,
`sbatch retrain_cgan_baseline.slurm` / `retrain_diffusion_baseline.slurm` from this
directory; elsewhere, from the repo root, run the in-repo reference template
(engiopt's own training script publishes to HuggingFace since PR #75 and logs no
W&B artifact):

```bash
for SEED in 1 2 3 4 5; do
  python benchmarks/problems/training_code_beams2d/templates/diffusion_2d_cond/diffusion_2d_cond.py \
    --problem-id beams2d --seed "$SEED" --n-epochs 100 \
    --track --save-model \
    --wandb-project engiopt-clean-100 --wandb-entity gioelemo-ethz
done
```

**Step 2 — evaluate the retrained artifacts into this directory:**

```bash
./benchmarks/problems/training_code_beams2d/data/baseline/generate_baselines.sh \
  --algorithm diffusion_2d_cond --parallel 4
```

This writes `diffusion_2d_cond_seed{1..5}_metrics.csv` here. Commit them.

Flags (all optional): `--algorithm` (default `diffusion_2d_cond`; pass
`cgan_cnn_2d` to reproduce the cGAN baseline), `--seeds "1 2 3 4 5"`,
`--wandb-project`, `--wandb-entity`, `--parallel N`.

## Verify

```bash
head -2 benchmarks/problems/training_code_beams2d/data/baseline/diffusion_2d_cond_seed1_metrics.csv
```

Expect one data row with `model_id = diffusion_2d_cond`, `n_samples = 50`,
`sigma = 10.0`, and a positive `mmd`. Then a diffusion trial's `model_quality`
grades against it (non-null `baseline_mmd`, `model_quality_graded = True`).
