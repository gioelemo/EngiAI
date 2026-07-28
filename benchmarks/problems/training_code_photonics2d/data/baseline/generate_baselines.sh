#!/usr/bin/env bash
# Generate per-seed baseline metric CSVs for the TRAINING-CODE benchmark.
#
# These are the reference against which the scorer grades an agent-authored
# model's design quality (``training_code_scorer._baseline_mmd`` reads the ``mmd``
# column of ``{algorithm}_seed{seed}_metrics.csv`` from THIS directory).
#
# Provenance (important): unlike the HPC-train baselines -- which evaluate the
# OFFICIAL published EngiOpt models under engibench/engiopt -- the training-code
# baselines come from a FRESH RETRAIN in a clean WandB project (defaults:
# gioelemo-ethz/engiopt-clean-100, 100 epochs) on the SAME cluster infra as the
# agent grid, so the per-seed baseline_mmd/agent_mmd grade isn't confounded by
# hardware. This script only runs the EVAL step (download the retrained artifact
# + sample + metrics); the retrain itself is a separate GPU step (README.md).
# For photonics the algorithm is cGAN only (--problem-id defaults to photonics2d).
#
# Usage:
#   # After retraining the cGAN in the clean project (see README.md):
#   ./benchmarks/problems/training_code_photonics2d/data/baseline/generate_baselines.sh
#   ./...generate_baselines.sh --parallel 4
#   ./...generate_baselines.sh --wandb-entity <you> --wandb-project engiopt-clean-100
#   ./...generate_baselines.sh --seeds "1 2 3 4 5"
#
# Prerequisites:
#   - engiopt package installed (pip install -e .)
#   - WandB credentials configured (wandb login)
#   - The retrained artifacts must already exist in the target WandB project
#     (run the retrain step in README.md first).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"

# ── Defaults (overridable via flags) ─────────────────────────────────────────
MAX_PARALLEL=1            # sequential by default (safe)
ALGO="cgan_cnn_2d"        # photonics runs the cGAN algorithm only
SEEDS_STR="1 2 3 4 5"     # the 5-seed photonics training-code baseline
PROBLEM_ID="photonics2d"  # this problem's EngiBench id (overridable, e.g. beams2d)
WANDB_PROJECT="engiopt-clean-100"  # the clean retrain project (NOT official engiopt)
WANDB_ENTITY="gioelemo-ethz"       # the retrain lives under the user's own entity

while [[ $# -gt 0 ]]; do
    case "$1" in
        --parallel|-j)      MAX_PARALLEL="$2"; shift 2 ;;
        --algorithm)        ALGO="$2"; shift 2 ;;
        --problem-id)       PROBLEM_ID="$2"; shift 2 ;;
        --seeds)            SEEDS_STR="$2"; shift 2 ;;
        --wandb-project)    WANDB_PROJECT="$2"; shift 2 ;;
        --wandb-entity)     WANDB_ENTITY="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--algorithm ALGO] [--problem-id ID] [--seeds \"1 2 3 ...\"]"
            echo "          [--wandb-project P] [--wandb-entity E] [--parallel N]"
            echo "  Runs the EVAL step only; run the Step-1 retrain first (see README.md)."
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            echo "Usage: $0 [--algorithm ALGO] [--problem-id ID] [--seeds \"...\"] [--wandb-project P] [--wandb-entity E] [--parallel N]" >&2
            exit 1
            ;;
    esac
done

# ── Validate inputs (fail fast, not deep in a per-seed log) ──────────────────
# A mistyped algorithm would otherwise become `python -m engiopt.<typo>...` and
# fail with a confusing ModuleNotFoundError; catch it up front.
case "${ALGO}" in
    cgan_cnn_2d|diffusion_2d_cond) ;;
    *)
        echo "Unknown --algorithm '${ALGO}' (expected: cgan_cnn_2d, diffusion_2d_cond)." >&2
        exit 1
        ;;
esac
if ! [[ "${MAX_PARALLEL}" =~ ^[1-9][0-9]*$ ]]; then
    echo "--parallel must be a positive integer, got '${MAX_PARALLEL}'." >&2
    exit 1
fi

# ── Fixed metric config (MUST match the scorer + the committed cGAN baseline) ─
# PROBLEM_ID is set from --problem-id above (default photonics2d).
N_SAMPLES=50   # matches cgan_cnn_2d_seed*_metrics.csv (n_samples column)
SIGMA=10.0     # matches cgan_cnn_2d_seed*_metrics.csv (sigma column)

read -r -a SEEDS <<< "${SEEDS_STR}"

echo "============================================================"
echo "Training-Code Baseline Generation (fresh-retrain provenance)"
echo "============================================================"
echo "  Algorithm:    ${ALGO}"
echo "  Seeds:        ${SEEDS[*]}"
echo "  Problem:      ${PROBLEM_ID}"
echo "  N samples:    ${N_SAMPLES}"
echo "  Sigma:        ${SIGMA}"
echo "  WandB:        ${WANDB_ENTITY}/${WANDB_PROJECT}"
echo "  Max parallel: ${MAX_PARALLEL}"
echo "  Output dir:   ${SCRIPT_DIR}"
echo "============================================================"

cd "${PROJECT_ROOT}"

LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "${LOG_DIR}"

# Track PIDs and job names via parallel indexed arrays (bash 3.2 compatible).
PID_LIST=()
NAME_LIST=()
FAILED=()
SUCCEEDED=0
TOTAL=${#SEEDS[@]}

reap_finished() {
    local new_pids=()
    local new_names=()
    local i=0
    while [ $i -lt ${#PID_LIST[@]} ]; do
        local pid="${PID_LIST[$i]}"
        local name="${NAME_LIST[$i]}"
        if ! kill -0 "$pid" 2>/dev/null; then
            if wait "$pid"; then
                echo "  [DONE] ${name}"
                SUCCEEDED=$((SUCCEEDED + 1))
            else
                echo "  [FAIL] ${name}"
                FAILED+=("${name}")
            fi
        else
            new_pids+=("$pid")
            new_names+=("$name")
        fi
        i=$((i + 1))
    done
    PID_LIST=("${new_pids[@]+"${new_pids[@]}"}")
    NAME_LIST=("${new_names[@]+"${new_names[@]}"}")
}

wait_for_slot() {
    while [ ${#PID_LIST[@]} -ge ${MAX_PARALLEL} ]; do
        sleep 1
        reap_finished
    done
}

wait_all() {
    while [ ${#PID_LIST[@]} -gt 0 ]; do
        sleep 1
        reap_finished
    done
}

LAUNCHED=0
for SEED in "${SEEDS[@]}"; do
    OUTPUT_CSV="${SCRIPT_DIR}/${ALGO}_seed${SEED}_metrics.csv"
    LOG_FILE="${LOG_DIR}/${ALGO}_seed${SEED}.log"
    JOB_NAME="${ALGO}_seed${SEED}"

    # Remove existing file to avoid append duplicates.
    rm -f "${OUTPUT_CSV}"

    wait_for_slot

    LAUNCHED=$((LAUNCHED + 1))
    echo "[${LAUNCHED}/${TOTAL}] Launching ${JOB_NAME} (log: ${LOG_FILE})"

    # MMD-only twin (src/tools/evaluate_cgan_mmd_only.py) instead of engiopt's
    # evaluate_cgan_cnn_2d: photonics simulate() costs ~80 min/seed and the scorer
    # grades on mmd alone, so we compute mmd (+dpp) directly and skip the solve.
    python -m src.tools.evaluate_cgan_mmd_only \
        --problem-id "${PROBLEM_ID}" \
        --seed "${SEED}" \
        --n-samples "${N_SAMPLES}" \
        --sigma "${SIGMA}" \
        --wandb-project "${WANDB_PROJECT}" \
        --wandb-entity "${WANDB_ENTITY}" \
        --output-csv "${OUTPUT_CSV}" \
        > "${LOG_FILE}" 2>&1 &

    PID_LIST+=($!)
    NAME_LIST+=("${JOB_NAME}")
done

echo ""
echo "All jobs launched. Waiting for remaining ${#PID_LIST[@]} to finish..."
wait_all

echo ""
echo "============================================================"
echo "  Baseline Generation Complete"
echo "  Succeeded: ${SUCCEEDED}/${TOTAL}"
echo "  Failed:    ${#FAILED[@]}/${TOTAL}"
echo "============================================================"

echo ""
echo "Generated files:"
ls -la "${SCRIPT_DIR}/${ALGO}"_seed*.csv 2>/dev/null || echo "  (none)"

if [ ${#FAILED[@]} -gt 0 ]; then
    echo ""
    echo "WARNING: the following baselines failed:"
    for f in "${FAILED[@]}"; do
        echo "  - ${f} (see ${LOG_DIR}/${f}.log)"
    done
    echo ""
    echo "Most common cause: the retrained artifact for that seed does not exist"
    echo "in ${WANDB_ENTITY}/${WANDB_PROJECT} yet -- run the retrain step (README.md)."
    exit 1
fi

echo ""
echo "All baselines generated successfully!"
