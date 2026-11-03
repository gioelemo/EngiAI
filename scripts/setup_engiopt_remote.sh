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
# Training jobs run a script shipped from EngiAI -- the in-repo reference template
# embedded in the SLURM file, or an agent-authored file uploaded to
# ~/training_scripts -- so the venv (engibench + engiopt) is what they need; the
# clone is where engiopt is installed from (editable). Defaults match the Settings
# UI (slurm_project_path, slurm_venv_path).
#
# Idempotent by default: an existing clone is fetched and checked out to the pin,
# an existing venv is reused, and engibench is reinstalled only when the commit
# actually recorded in the venv differs from the pin.
#
# That last check matters. The engibench pin is a git commit, but every commit
# reports the same version string (0.2.0), so a plain `pip install` against an
# already-populated venv considers the requirement satisfied and leaves the OLD
# code in place while reporting success. Bumping the pin here is therefore not
# enough on its own -- hence the commit comparison and the forced reinstall.
#
# --reinstall reinstalls the pinned packages into the existing venv without
# recreating it (cheap; keeps torch and the other heavy deps). --force wipes the
# clone and the venv and rebuilds everything from scratch (slow).
#
# Usage:
#   ./setup_engiopt_remote.sh [--force] [--reinstall] [--skip-modules] [--help]
#
# Override any default via environment variables, e.g.:
#   VENV_DIR=$SCRATCH/venvs/engiai ./setup_engiopt_remote.sh

set -euo pipefail

# --- Pinned versions ---------------------------------------------------------
# These fall back to literals so the script still works when copied to a cluster
# on its own, but when a checkout is present the pins are read straight out of
# pyproject.toml. The literals below drifted two pins behind once already; the
# lookup keeps that from recurring silently.
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYPROJECT="$REPO_ROOT/pyproject.toml"

pin_from_pyproject() {  # $1 = repo name as it appears in the git URL
  [[ -f "$PYPROJECT" ]] || return 1
  sed -n "s|.*$1\.git@\([0-9a-f]\{40\}\).*|\1|p" "$PYPROJECT" | head -1
}

ENGIBENCH_REPO="${ENGIBENCH_REPO:-https://github.com/IDEALLab/EngiBench.git}"
ENGIBENCH_COMMIT="${ENGIBENCH_COMMIT:-$(pin_from_pyproject EngiBench || true)}"
ENGIBENCH_COMMIT="${ENGIBENCH_COMMIT:-dbd753b4ddf15b4f81800e4b359c2c0994b297b9}"
ENGIOPT_REPO="${ENGIOPT_REPO:-https://github.com/IDEALLab/EngiOpt.git}"
ENGIOPT_COMMIT="${ENGIOPT_COMMIT:-$(pin_from_pyproject EngiOpt || true)}"
ENGIOPT_COMMIT="${ENGIOPT_COMMIT:-7a98ba52107ccd42d91809f276a1bf7339c85898}"

# --- Target locations (defaults match the Settings UI) -----------------------
ENGIOPT_DIR="${ENGIOPT_DIR:-$HOME/EngiOpt}"
VENV_DIR="${VENV_DIR:-$HOME/venvs/engiai}"

# --- Environment modules (same env vars the SLURM runtime reads) -------------
SLURM_STACK_MODULE="${SLURM_STACK_MODULE:-stack/2024-06}"
SLURM_GCC_MODULE="${SLURM_GCC_MODULE:-gcc/12.2.0}"
SLURM_PYTHON_MODULE="${SLURM_PYTHON_MODULE:-python_cuda/3.11.6}"
SLURM_CUDA_MODULE="${SLURM_CUDA_MODULE:-cuda/12.1.1}"  # the version python_cuda/3.11.6 depends on

FORCE=0
REINSTALL=0
SKIP_MODULES=0

# --- Argument parsing --------------------------------------------------------
usage() {
  # Print the leading comment block (skip the shebang, stop at the first code line).
  awk 'NR==1{next} /^#/{sub(/^# ?/,""); print; next} {exit}' "$0"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --force) FORCE=1 ;;
    --reinstall) REINSTALL=1 ;;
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

# Commit recorded for an installed distribution, or empty if absent. pip writes
# this into direct_url.json for VCS installs; it is the only reliable way to tell
# which commit is in the venv, since every engibench commit reports version 0.2.0.
installed_commit() {
  python - "$1" <<'PY' 2>/dev/null || true
import json, sys
try:
    from importlib.metadata import distribution
    raw = distribution(sys.argv[1]).read_text("direct_url.json") or "{}"
    print(json.loads(raw).get("vcs_info", {}).get("commit_id", ""))
except Exception:
    pass
PY
}

install_deps() {
  log "Upgrading pip"
  python -m pip install --quiet --upgrade pip

  # The [all] extra is required (mirrors pyproject.toml): engibench's problem
  # auto-discovery imports every problem module unconditionally, so every
  # problem's deps must be present even for problems the benchmark excludes.
  local spec="engibench[all] @ git+${ENGIBENCH_REPO}@${ENGIBENCH_COMMIT}"
  local current
  current="$(installed_commit engibench)"

  if [[ -z "$current" ]]; then
    log "Installing engibench[all] @ ${ENGIBENCH_COMMIT:0:8}"
    pip install "$spec"
  elif [[ "$current" != "$ENGIBENCH_COMMIT" || "$REINSTALL" -eq 1 ]]; then
    if [[ "$current" != "$ENGIBENCH_COMMIT" ]]; then
      log "engibench pin moved: ${current:0:8} -> ${ENGIBENCH_COMMIT:0:8}; reinstalling"
    else
      log "Reinstalling engibench at ${ENGIBENCH_COMMIT:0:8} (--reinstall)"
    fi
    # Two steps, deliberately. The first resolves any dependency the new commit
    # added but may leave the old code in place, because pip sees the constant
    # version 0.2.0 as already satisfying the requirement. The second replaces
    # the code itself; --no-deps keeps it from rebuilding torch and friends.
    pip install "$spec"
    pip install --force-reinstall --no-deps \
      "engibench @ git+${ENGIBENCH_REPO}@${ENGIBENCH_COMMIT}"
  else
    log "engibench already at pin ${ENGIBENCH_COMMIT:0:8}; nothing to do"
  fi

  # engiopt is editable off the clone, which setup_clone has already checked out
  # to the pin, so its code is current by construction; this refreshes metadata
  # and picks up any dependency the new commit added.
  log "Installing engiopt (editable) from $ENGIOPT_DIR"
  pip install -e "$ENGIOPT_DIR"
}

# --- 5. Verify ---------------------------------------------------------------
verify() {
  log "Verifying imports and pinned commits"
  # Asserting on the commit, not __version__: every engibench commit reports
  # 0.2.0, so the version tells you nothing about which code is installed.
  python - "$ENGIBENCH_COMMIT" "$(git -C "$ENGIOPT_DIR" rev-parse HEAD)" <<'PY'
import json, sys
from importlib.metadata import distribution

import engibench  # noqa: F401
import engiopt  # noqa: F401


def commit(name: str) -> str:
    try:
        raw = distribution(name).read_text("direct_url.json") or "{}"
        return json.loads(raw).get("vcs_info", {}).get("commit_id", "")
    except Exception:
        return ""


want_bench, engiopt_head = sys.argv[1], sys.argv[2]
got_bench = commit("engibench")
print(f"  engibench OK (commit {got_bench[:8] or 'unknown'})")
print(f"  engiopt   OK (clone at {engiopt_head[:8]})")

if got_bench != want_bench:
    print(
        f"ERROR: engibench is at {got_bench[:8] or 'unknown'} but the pin is "
        f"{want_bench[:8]}. Re-run with --reinstall.",
        file=sys.stderr,
    )
    raise SystemExit(1)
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
