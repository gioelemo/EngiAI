# Running the EngiAI agent harness on a Euler GPU node

## Why this exists

`validate_training_script` runs a 1-epoch **local** dry-run whose pass/fail is a
scored dimension — `dryrun`, **10 % of the composite `training_code_score`**
(`benchmarks/shared/scorers/training_code_scorer.py`, `_WEIGHTS`). The JMD results
table (`EngiAI-JMD-2026-Correct/tables/training_code.tex`, `tab:tc_results`)
reports that composite `S_tc` alongside the model-quality term `MQ`.

- For **cGAN** the 1-epoch dry-run finishes in ~30–60 s on a Mac → `dryrun` passes.
- For **diffusion** the same dry-run forces `--batch-size 4` → ~1000 UNet
  forward/backward batches, each hitting the Mac MPS bilinear-backward → CPU
  fallback → **30–60+ min/epoch**, so it can't clear the 600 s cap
  (`_LOCAL_DRYRUN_TIMEOUT_S`) and **times out every time** → `dryrun = 0` on every
  diffusion trial. That is a systematic **−0.10 `S_tc`** penalty which is a pure
  Mac artifact, not a model difference. The timeout also starves the agent's
  200-step recursion budget, producing spurious `job_completed=False` seed
  failures (`MQ = 0` for seeds that never actually trained).

Running the harness on a **GPU node** makes the identical dry-run finish in ~1 min
(like cGAN on the Mac) → `dryrun` passes, no thrash, clean `S_tc` **and** `MQ`.
Bonus: the ~27 min Mac functional-eval drops to ~1–2 min on GPU.

> Raising `_LOCAL_DRYRUN_TIMEOUT_S` is **not** a fix: a full diffusion dry-run
> epoch on the Mac needs a multi-hour cap, which would also make every *successful*
> validate take that long. The fix is the host, not the number.

## Prerequisites (one-time)

1. **Harness venv on the cluster.** `~/venvs/engiai` has engiopt but **not** the
   agent harness (`langgraph`/`weave` import fails). Create one with the full stack:
   ```bash
   python -m venv ~/venvs/engiai-harness
   source ~/venvs/engiai-harness/bin/activate
   pip install -e "$HOME/engineer-assistant[all]"
   ```
2. **Repo + secrets on the cluster.** Clone/pull engineer-assistant to the cluster,
   and copy your `.env` (API keys) to the checkout root — it is gitignored, do NOT
   commit it:
   ```bash
   scp .env euler-ideal:~/engineer-assistant/.env
   ```
3. **SSH submit target.** The agent submits the full 100-epoch training via
   SSH+`sbatch` (`HPC_HOST_ALIAS`, resolved by `config.hpc_host_alias`). From a
   compute node this must reach a login node — add an alias to the cluster's
   `~/.ssh/config` and set `HPC_HOST_ALIAS` to it. Verify:
   `ssh "$HPC_HOST_ALIAS" squeue -u $USER`.
4. **LLM API reachability.** Compute nodes reach the internet via `eth_proxy`.
   Verify before a run: `curl -sSI https://api.openai.com/v1/models | head -1`
   (expect `HTTP/.. 401`).

## Per-run (interactive)

```bash
# 1. Grab an interactive GPU node (gpuhe.4h -> 4 h max per session)
srun --gpus=rtx_4090:1 --cpus-per-task=4 --mem-per-cpu=7G --time=04:00:00 --pty bash

# 2. Load modules + venv + .env + submit target
export ENGIAI_REPO=$HOME/engineer-assistant
source "$ENGIAI_REPO/benchmarks/evaluations/euler_gpu_env.sh"

# 3. Run a cell -- the local dry-run now completes on the GPU
WEAVE_PROJECT=engiai-grid-diff-gpt-5-mini-t4-func \
TRAINING_CODE_WANDB_PROJECT=engiopt-grid-diff-gpt-5-mini-t4-func \
python benchmarks/evaluations/evaluate_agent.py \
  --problem training_code_beams2d --model openai:gpt-5-mini \
  --prompt-style t4-func-terse --samples 5 --no-mmore \
  --algorithm diffusion_2d_cond

# 4. extract_data.py + compute_hpc_metrics.py as usual (see CLAUDE.md grid commands)
```

## Notes

- **4 h session cap.** One diffusion cell (~5 seeds × ~30 min on GPU) ≈ 2.5–3 h, so
  ~1 cell per interactive session. For the whole grid, wrap step 3 in an `sbatch`
  GPU job (same env) and confirm the API proxy + submit target work from a batch
  context.
- **Rerun scope.** Because `S_tc` is dry-run-docked on *every* Mac diffusion trial,
  rerun **all** diffusion cells here — not only the `job_completed=False` seeds.
  Mac-collected `MQ` for seeds that *did* reach the cluster and finish is still
  valid, but their `S_tc` is not.
- **Mac-only fallback** (if the cluster harness install is impractical): gate the
  local dry-run to a fixed small batch count so it completes fast on any host. The
  `dryrun` dimension is binary (ran + passed), so both algorithms would still
  score 1.0 — but re-run cGAN under the same cap so the dimension's definition is
  uniform.
