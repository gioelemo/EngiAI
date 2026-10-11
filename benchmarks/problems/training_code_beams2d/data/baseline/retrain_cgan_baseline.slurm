#!/bin/bash
# Step-1: retrain the cGAN reference baseline for the EXTRA seeds 6-10 in the
# clean WandB project (engiopt-clean-100), 100 epochs, as a SLURM ARRAY job on
# Euler. Extends the committed 5-seed baseline (seeds 1-5) to 10 seeds for the
# promised statistics (P4.1). Each array task trains one seed and uploads a
# `beams2d_cgan_cnn_2d_model:seed_{SEED}` artifact. The eval (Step 2) runs
# LOCALLY afterwards via generate_baselines.sh --algorithm cgan_cnn_2d --seeds "6 7 8 9 10".
#
# Submit:   sbatch retrain_cgan_baseline.slurm   # here or from the repo root
# Watch:    squeue -u $USER   ;   tail -f cgan_baseline_seed*_*.out
#
#SBATCH --job-name=cgan_baseline_retrain
#SBATCH --array=6-10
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
PROBLEM_DIR="training_code_beams2d"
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

RUN_DIR="${SCRATCH:-$HOME}/engiopt_clean_baseline/cgan_cnn_2d_seed${SEED}"
mkdir -p "$RUN_DIR"
cd "$RUN_DIR"

# --- retrain the reference cGAN model (100 epochs) into engiopt-clean-100 ------
# --n-epochs 100 is load-bearing: the training default is 200, but the committed
# seeds 1-5 baselines were retrained at 100 to match grid_100ep. Seeds 6-10 MUST
# match or the per-seed model-quality grade is confounded.
echo "[seed ${SEED}] retraining cgan_cnn_2d @ 100 epochs -> engiopt-clean-100"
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
    --problem-id beams2d --seed "$SEED" --n-epochs 100 \
    --track --save-model \
    --wandb-project engiopt-clean-100 --wandb-entity gioelemo-ethz

echo "[seed ${SEED}] done"
