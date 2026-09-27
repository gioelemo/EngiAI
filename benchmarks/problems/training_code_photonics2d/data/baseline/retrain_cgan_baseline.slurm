#!/bin/bash
# Step-1: retrain the cGAN reference baseline for the 5 photonics seeds 1-5 in
# the clean WandB project (engiopt-clean-100), 100 epochs, as a SLURM ARRAY job
# on Euler. This is the INITIAL photonics baseline (the cross-problem counterpart
# to the beams2d cGAN baseline). Each array task trains one seed and uploads a
# `photonics2d_cgan_cnn_2d_generator:seed_{SEED}` artifact. The eval (Step 2) runs
# LOCALLY afterwards via generate_baselines.sh (defaults to seeds "1 2 3 4 5").
#
# Run on Euler (NOT locally): the agent grid also trains on Euler GPUs, so the
# baseline must share that infra or the per-seed baseline_mmd/agent_mmd grade is
# confounded by hardware.
#
# Submit:   sbatch retrain_cgan_baseline.slurm   # here or from the repo root
# Watch:    squeue -u $USER   ;   tail -f cgan_baseline_seed*_*.out
#
#SBATCH --job-name=cgan_photonics_baseline
#SBATCH --array=1-5
#SBATCH --time=00:45:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=7GB
#SBATCH --gpus=rtx_4090:1
#SBATCH --output=cgan_baseline_seed%a_%A.out
#SBATCH --error=cgan_baseline_seed%a_%A.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=gioelemo@ethz.ch   # <-- change, or delete these two mail lines

# NOTE: no `set -e` -- Lmod returns non-zero on the (harmless) cuda-dependency
# warning, which would otherwise kill the job right after `module load`. Matches
# the benchmark's own generated jobs.
SEED=$SLURM_ARRAY_TASK_ID

# --- environment (mirrors the benchmark's cluster convention) ----------------
module purge
module load stack/2024-06 gcc/12.2.0 python_cuda/3.11.6 cuda/12.8.0 eth_proxy
source ~/venvs/engiai/bin/activate     # <-- your engiopt venv (adjust if different)

# WandB auth: rely on `wandb login` on the cluster (~/.netrc), OR export
# WANDB_API_KEY in your submit env. Do NOT hard-code the key in this file.
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export HF_HOME="${SCRATCH:-$HOME}/models"
export HF_DATASETS_CACHE="${SCRATCH:-$HOME}/datasets"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"

# --- isolated per-seed run dir (keeps model.pth / images from colliding) ------
# The reference template lives in this repo. Find the checkout from the
# submit directory, not from this script's path: sbatch runs a spooled COPY of
# the file, so BASH_SOURCE points into slurmd's spool dir, not the checkout.
# Walking up from the submit directory accepts both this directory and the
# repo root (see Submit above).
PROBLEM_DIR="training_code_photonics2d"
TEMPLATE_REL="benchmarks/problems/${PROBLEM_DIR}/templates/cgan_cnn_2d/cgan_cnn_2d.py"
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
while [[ "$REPO_ROOT" != / && ! -f "$REPO_ROOT/$TEMPLATE_REL" ]]; do
    REPO_ROOT="$(dirname -- "$REPO_ROOT")"
done
TEMPLATE="$REPO_ROOT/$TEMPLATE_REL"
if [[ ! -f "$TEMPLATE" ]]; then
    echo "ERROR: $TEMPLATE_REL not found above ${SLURM_SUBMIT_DIR:-$PWD}" >&2
    echo "       (submit from inside the EngiAI checkout: this directory or the repo root)" >&2
    exit 1
fi

RUN_DIR="${SCRATCH:-$HOME}/engiopt_clean_baseline/photonics2d_cgan_cnn_2d_seed${SEED}"
mkdir -p "$RUN_DIR"
cd "$RUN_DIR"

# --- retrain the reference cGAN model (100 epochs) into engiopt-clean-100 ------
# --n-epochs 100 is load-bearing: the training default is 200, but the agent
# grid trains at 100 (TRAINING_CODE_EPOCHS / n_epochs default), so the baseline
# MUST match at 100 or the per-seed model-quality grade is confounded.
echo "[seed ${SEED}] retraining cgan_cnn_2d on photonics2d @ 100 epochs -> engiopt-clean-100"
# engiopt's training script no longer logs a W&B artifact: since PR #75 it
# calls save_checkpoint_package(checkpoint_backend="hf") and publishes to
# HuggingFace instead. Our evaluation resolves checkpoints by the W&B name
# {problem}_{algo}_generator:seed_{n}, so a retrain through it would produce
# nothing our scorer can read.
#
# Train the REFERENCE TEMPLATE instead. It still logs that artifact, and it is
# also the code agents are shown and graded against -- which makes the baseline
# literally "what the reference implementation scores", the thing
# model_quality = baseline_mmd / agent_mmd is supposed to mean.
python "$TEMPLATE" \
    --problem-id photonics2d --seed "$SEED" --n-epochs 100 \
    --track --save-model \
    --wandb-project engiopt-clean-100 --wandb-entity gioelemo-ethz

echo "[seed ${SEED}] done"
