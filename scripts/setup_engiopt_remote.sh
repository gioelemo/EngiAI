#!/usr/bin/env bash
#
# setup_engiopt_remote.sh — one-time HPC setup for EngiAI training jobs.
#
# Run this ON the cluster (e.g. ETH Euler) after SSHing in. It:
#   1. loads the required environment modules
#   2. clones EngiOpt at the pinned commit into $ENGIOPT_DIR (default $HOME/EngiOpt)
#   3. creates a Python venv at $VENV_DIR (default $HOME/venvs/engiai)
#   4. installs the pinned engibench + the cloned engiopt into that venv
#
# The HPC agent runs jobs with `cd $ENGIOPT_DIR && python engiopt/<algo>/<algo>.py`,
# so both the clone (for the script files) and the venv (for the importable package)
# are required. Defaults match the Settings UI (slurm_project_path, slurm_venv_path).
#
# Idempotent by default: an existing clone is fetched and checked out to the pin,
# and an existing venv is reused. Pass --force to wipe and recreate both.
#
# Usage:
#   ./setup_engiopt_remote.sh [--force] [--skip-modules] [--help]
#
# Override any default via environment variables, e.g.:
#   VENV_DIR=$SCRATCH/venvs/engiai ./setup_engiopt_remote.sh

set -euo pipefail

# --- Pinned versions (keep in sync with pyproject.toml) ----------------------
ENGIBENCH_REPO="${ENGIBENCH_REPO:-https://github.com/IDEALLab/EngiBench.git}"
ENGIBENCH_COMMIT="${ENGIBENCH_COMMIT:-221605876556e23bb97ae3c73d58c74fa7338473}"
ENGIOPT_REPO="${ENGIOPT_REPO:-https://github.com/IDEALLab/EngiOpt.git}"
ENGIOPT_COMMIT="${ENGIOPT_COMMIT:-fb8fb12cfd0945bea0d335f06f8147af700e3ba0}"

# --- Target locations (defaults match the Settings UI) -----------------------
ENGIOPT_DIR="${ENGIOPT_DIR:-$HOME/EngiOpt}"
VENV_DIR="${VENV_DIR:-$HOME/venvs/engiai}"

# --- Environment modules (same env vars the SLURM runtime reads) -------------
SLURM_STACK_MODULE="${SLURM_STACK_MODULE:-stack/2024-06}"
SLURM_GCC_MODULE="${SLURM_GCC_MODULE:-gcc/12.2.0}"
SLURM_PYTHON_MODULE="${SLURM_PYTHON_MODULE:-python_cuda/3.11.6}"
SLURM_CUDA_MODULE="${SLURM_CUDA_MODULE:-cuda/12.1.1}"  # the version python_cuda/3.11.6 depends on

FORCE=0
SKIP_MODULES=0

# --- Argument parsing --------------------------------------------------------
usage() {
  # Print the leading comment block (skip the shebang, stop at the first code line).
  awk 'NR==1{next} /^#/{sub(/^# ?/,""); print; next} {exit}' "$0"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --force) FORCE=1 ;;
    --skip-modules) SKIP_MODULES=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; echo "Try --help." >&2; exit 2 ;;
  esac
  shift
done

log() { printf '\n==> %s\n' "$*"; }

# --- 1. Load environment modules ---------------------------------------------
load_modules() {
  if [[ "$SKIP_MODULES" -eq 1 ]]; then
    log "Skipping module load (--skip-modules); assuming Python is already on PATH."
    return
  fi

  # `module` is a shell function that may not be inherited by this subshell;
  # initialise Lmod from the standard locations if it is missing.
  if ! command -v module &>/dev/null; then
    if [[ -n "${LMOD_PKG:-}" && -f "$LMOD_PKG/init/bash" ]]; then
      # shellcheck disable=SC1091
      source "$LMOD_PKG/init/bash"
    elif [[ -f /etc/profile.d/lmod.sh ]]; then
      # shellcheck disable=SC1091
      source /etc/profile.d/lmod.sh
    fi
  fi

  if ! command -v module &>/dev/null; then
    echo "ERROR: 'module' command not found. Run on a cluster login node, or pass" >&2
    echo "       --skip-modules if Python ${SLURM_PYTHON_MODULE} is already available." >&2
    exit 1
  fi

  log "Loading modules: $SLURM_STACK_MODULE $SLURM_GCC_MODULE $SLURM_PYTHON_MODULE $SLURM_CUDA_MODULE"
  # Lmod init scripts reference unset vars, and `module load` can exit non-zero on a
  # dependency warning even when the interpreter loads fine; relax errexit/nounset
  # around the calls and verify Python afterwards rather than trusting the exit code.
  set +u +e
  module purge
  module load "$SLURM_STACK_MODULE" "$SLURM_GCC_MODULE" "$SLURM_PYTHON_MODULE" "$SLURM_CUDA_MODULE"
  set -u -e

  if ! command -v python &>/dev/null; then
    echo "ERROR: 'python' not found after loading modules. Check the module names" >&2
    echo "       (SLURM_PYTHON_MODULE=$SLURM_PYTHON_MODULE)." >&2
    exit 1
  fi
}

# --- 2. Clone (or update) EngiOpt at the pinned commit -----------------------
setup_clone() {
  if [[ "$FORCE" -eq 1 && -d "$ENGIOPT_DIR" ]]; then
    log "Removing existing clone at $ENGIOPT_DIR (--force)"
    rm -rf "$ENGIOPT_DIR"
  fi

  if [[ -d "$ENGIOPT_DIR/.git" ]]; then
    log "EngiOpt clone exists at $ENGIOPT_DIR; checking out pin $ENGIOPT_COMMIT"
    git -C "$ENGIOPT_DIR" fetch --quiet origin "$ENGIOPT_COMMIT" \
      || git -C "$ENGIOPT_DIR" fetch --quiet origin
  else
    if [[ -d "$ENGIOPT_DIR" && -n "$(ls -A "$ENGIOPT_DIR" 2>/dev/null)" ]]; then
      echo "ERROR: $ENGIOPT_DIR exists but is not a git repo (perhaps an interrupted" >&2
      echo "       clone). Pass --force to remove and re-clone it." >&2
      exit 1
    fi
    log "Cloning EngiOpt into $ENGIOPT_DIR"
    git clone --quiet "$ENGIOPT_REPO" "$ENGIOPT_DIR"
  fi
  git -C "$ENGIOPT_DIR" checkout --quiet "$ENGIOPT_COMMIT"
}

# --- 3. Create the virtual environment ---------------------------------------
setup_venv() {
  if [[ "$FORCE" -eq 1 && -d "$VENV_DIR" ]]; then
    log "Removing existing venv at $VENV_DIR (--force)"
    rm -rf "$VENV_DIR"
  fi

  if [[ -f "$VENV_DIR/bin/activate" ]]; then
    log "Reusing existing venv at $VENV_DIR"
  elif [[ -d "$VENV_DIR" && -n "$(ls -A "$VENV_DIR" 2>/dev/null)" ]]; then
    echo "ERROR: $VENV_DIR exists but is not a valid venv (no bin/activate)." >&2
    echo "       Pass --force to remove and recreate it." >&2
    exit 1
  else
    log "Creating venv at $VENV_DIR using $(python --version 2>&1)"
    mkdir -p "$(dirname "$VENV_DIR")"
    python -m venv "$VENV_DIR"
  fi

  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
}

# --- 4. Install pinned dependencies ------------------------------------------
install_deps() {
  log "Upgrading pip"
  python -m pip install --quiet --upgrade pip

  # Install engibench at the pin first so the editable engiopt install below
  # finds it already satisfied and does not pull a different version. The [all]
  # extra is required (mirrors pyproject.toml): engibench's problem
  # auto-discovery imports every problem module unconditionally, and
  # thermoelastic3d has a top-level `import napari`, so napari/mmapy/pyamg must
  # be present even though the benchmark excludes that problem.
  log "Installing engibench[all] @ $ENGIBENCH_COMMIT"
  pip install "engibench[all] @ git+${ENGIBENCH_REPO}@${ENGIBENCH_COMMIT}"

  log "Installing engiopt (editable) from $ENGIOPT_DIR"
  pip install -e "$ENGIOPT_DIR"
}

# --- 5. Verify ---------------------------------------------------------------
verify() {
  log "Verifying imports"
  python - <<'PY'
import engibench
import engiopt
print(f"  engibench OK ({getattr(engibench, '__version__', 'unknown')})")
print(f"  engiopt   OK ({getattr(engiopt, '__version__', 'unknown')})")
PY
}

main() {
  load_modules
  setup_clone
  setup_venv
  install_deps
  verify

  cat <<EOF

Setup complete.
  EngiOpt clone : $ENGIOPT_DIR
  Virtual env   : $VENV_DIR

These match the Settings UI defaults (EngiOpt Path, Virtual Environment Path).
The HPC agent will activate the venv and run training from the clone.

To use the environment interactively:
  module load $SLURM_STACK_MODULE $SLURM_GCC_MODULE $SLURM_PYTHON_MODULE $SLURM_CUDA_MODULE
  source $VENV_DIR/bin/activate
EOF
}

main
