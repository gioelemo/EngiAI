#!/usr/bin/env bash
# Source this on an Euler GPU compute node (inside `srun ... --pty bash`) to run
# the EngiAI agent harness (evaluate_agent) where the 1-epoch *local* dry-run in
# validate_training_script actually completes (~1 min on GPU vs a >600 s timeout
# on a Mac for the diffusion UNet). Running the harness here makes the `dryrun`
# dimension of the composite training_code_score pass, so diffusion trials get a
# clean, cGAN-comparable S_tc (and MQ). See euler_gpu_runbook.md for the why.
#
# NO `set -e`: Lmod returns a non-zero code on the benign
#   "cuda/12.1.1 required by python_cuda" warning,
# which would otherwise abort this sourced script right after `module load`.

# --- paths (override before sourcing if your layout differs) -----------------
export ENGIAI_REPO="${ENGIAI_REPO:-$HOME/engineer-assistant}"
export ENGIAI_VENV="${ENGIAI_VENV:-$HOME/venvs/engiai-harness}"

# --- modules (known-good pins; cuda/12.8.0, NOT the stale 12.4.1 default) -----
module purge
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6 cuda/12.8.0 eth_proxy

# --- harness venv (must contain engineer-assistant[all]; see runbook prereq 1)-
# shellcheck disable=SC1091
source "$ENGIAI_VENV/bin/activate"

# --- secrets/config from the repo .env (API keys, HPC_HOST_ALIAS, WANDB, ...) -
# `set -a; source; set +a` exports every key WITHOUT printing any value.
set -a
# shellcheck disable=SC1091
source "$ENGIAI_REPO/.env"
set +a

# --- SLURM submission target reachable FROM the compute node ------------------
# The agent submits the full 100-epoch training via SSH+sbatch (config.hpc_host_alias).
# From a compute node this must reach a login node: add an alias to the cluster's
# ~/.ssh/config and set HPC_HOST_ALIAS to it. Verify: ssh "$HPC_HOST_ALIAS" squeue -u $USER
export HPC_HOST_ALIAS="${HPC_HOST_ALIAS:-euler-login}"   # <-- set to your login-node alias

# --- diffusion 100ep ~44 min; the 45-min SLURM default truncates it ----------
export SLURM_TIME="${SLURM_TIME:-04:00:00}"

# --- grid results tree (match your Mac layout so extract_data / plots line up)-
export GRID="${GRID:-${SCRATCH:-$HOME}/engiai_grid}"
export EVAL_RESULTS_BASE_DIR="$GRID/models"

echo "[euler_gpu_env] venv=$ENGIAI_VENV  HPC_HOST_ALIAS=$HPC_HOST_ALIAS  SLURM_TIME=$SLURM_TIME"
echo "[euler_gpu_env] GRID=$GRID"
echo "[euler_gpu_env] verify submit target:  ssh \"\$HPC_HOST_ALIAS\" squeue -u \$USER"
echo "[euler_gpu_env] verify LLM API proxy :  curl -sSI https://api.openai.com/v1/models | head -1   # expect HTTP/.. 401"
