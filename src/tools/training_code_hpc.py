"""Euler/SSH-dependent tools for the training-code-generation workflow.

The local half of the workflow (write + validate a candidate training file)
lives in ``training_code_gen.py`` and needs no cluster. This module owns the
step that bridges to HPC: turning the agent's *custom* training file into a
submittable SLURM job.

Why a new tool (the gap ``generate_training_command`` can't fill)
----------------------------------------------------------------
``engiopt.generate_training_command`` hard-codes
``python engiopt/<algo>/<algo>.py`` -- it can only run a script that already
ships inside the EngiOpt clone on the cluster. The training-code benchmark asks
the agent to author a *new* file, so it must be transferred to the cluster and
run as ``python <remote_path>.py``. :func:`generate_training_slurm` does exactly
that: it uploads the candidate and emits a SLURM wrapper that runs it, reusing
``_build_slurm_script`` so the module/venv/wandb/HF environment never drifts
from the rest of the HPC tooling.

The emitted ``.slurm`` is written locally; the existing ``submit_slurm_job``
tool ships it to the cluster and ``sbatch``-es it (the uploaded ``.py`` is
already in place, referenced by absolute remote path).

The remaining Euler tools (``validate_slurm_script``, ``dryrun_training_script``,
``diagnose_job_failure``) land in a follow-up PR.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from config import config
from src.tools.engiopt import (
    TrainingConfig,
    _build_slurm_script,
    _resolve_slurm_config,
)
from src.tools.hpc import create_hpc_connection

logger = logging.getLogger(__name__)

# Where the uploaded candidate scripts live on the cluster. Kept separate from
# the EngiOpt clone so an agent-authored file never collides with a real engiopt
# algorithm. The venv (not cwd) provides engibench/engiopt, so the file runs
# fine from here.
_REMOTE_SCRIPT_DIR = "~/training_scripts"

# `remote_name` and `problem_id` are interpolated into the bash command that
# sbatch runs on the cluster (and the stem becomes the wandb artifact name), so
# they must be plain identifiers -- no spaces or shell metacharacters that could
# break or hijack the command. Reject anything else rather than try to escape
# (the command intentionally relies on $HOME/$SCRATCH expansion). Mirrors the
# validate_hostname/validate_username guards in hpc.py.
_SAFE_SCRIPT_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.py$")
_SAFE_PROBLEM_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _training_command(
    remote_script: str, run_dir: str, problem_id: str, seed: int, n_epochs: int
) -> str:
    """Build the ``python <remote_script> ...`` invocation for the SLURM body.

    Prefixed with ``mkdir -p <run_dir> && cd <run_dir> &&`` so the training run
    executes from an isolated per-``(algo, seed)`` directory. This overrides the
    ``cd $HOME/EngiOpt`` that ``_build_slurm_script`` emits ahead of the command:
    a candidate training file writes its checkpoints / ``images/`` to *relative*
    paths (e.g. ``th.save(..., "generator.pth")``), so without this they would
    land in -- and pollute -- the EngiOpt clone, and concurrent seeds would race
    on the same ``generator.pth`` (one job could upload another's weights under
    its own ``seed_{seed}`` alias). The venv (not cwd) provides engibench/engiopt,
    so running from elsewhere is safe.

    ``--track`` + ``--save-model`` are mandatory: the eval companion resolves the
    trained model from the ``{problem_id}_{algo}_generator:seed_{seed}`` wandb
    artifact, which only exists if training both tracked the run and saved the
    model. WANDB_ENTITY/WANDB_PROJECT/WANDB_API_KEY are exported by the SLURM
    preamble (``_build_slurm_script``), so they don't need to be on the command.
    """
    return (
        f"mkdir -p {run_dir} && cd {run_dir} && "
        f'python {remote_script} --problem-id "{problem_id}" '
        f"--track --save-model --n-epochs {n_epochs} --seed {seed}"
    )


@tool
def generate_training_slurm(
    script_path: str,
    seed: int = 1,
    n_epochs: int = 200,
    problem_id: str = "beams2d",
    host_alias: str | None = None,
) -> dict[str, Any]:
    """Upload a candidate training script to HPC and generate its SLURM job.

    The bridge between authoring a training file locally and running it on the
    cluster. Given a validated training ``.py`` (e.g. the ``script_path`` from
    ``write_training_script``), this:

      1. uploads it to ``~/training_scripts/<name>.py`` on the cluster, and
      2. writes a SLURM wrapper locally that activates the EngiAI venv and runs
         ``python ~/training_scripts/<name>.py --problem-id ... --track
         --save-model --n-epochs ... --seed ...`` from an isolated
         ``$SCRATCH/engiai_training/<algo>_seed<seed>`` directory (so each run's
         relative checkpoint/image outputs stay separate and never touch the
         EngiOpt clone).

    Submit the returned ``slurm_file`` with ``submit_slurm_job`` -- the script is
    already uploaded, so submission only ships the ``.slurm`` and ``sbatch``-es
    it. The training run is tracked and the model saved so that ``evaluate_model``
    can later download the ``..._generator`` artifact for the same seed.

    The ``algorithm`` name is derived from the script's filename stem (the
    training file sets ``algo = basename(__file__)``, and the wandb artifact is
    ``{problem_id}_{algo}_generator``). Pass the returned ``algorithm`` to
    ``evaluate_model`` so it resolves the right artifact.

    Args:
        script_path: Path to the local candidate training ``.py`` (typically from
            ``write_training_script``).
        seed: Random seed for the run; also the wandb artifact's ``seed_{seed}``
            alias (default: 1).
        n_epochs: Number of training epochs (default: 200).
        problem_id: EngiBench problem identifier (default: ``beams2d``).
        host_alias: SSH host alias from ``~/.ssh/config``. Defaults to
            ``HPC_HOST_ALIAS`` from the environment.

    Returns:
        On success: ``{success: True, slurm_file, remote_script, algorithm,
        command, host_alias, message}``. On failure (missing file or SSH/upload
        error): ``{success: False, error, ...}``.
    """
    local_path = Path(script_path)
    if not local_path.exists():
        return {
            "success": False,
            "error": f"Training script not found: {script_path}",
        }

    if host_alias is None:
        host_alias = config.hpc_host_alias

    remote_name = local_path.name
    if not _SAFE_SCRIPT_NAME_RE.match(remote_name):
        return {
            "success": False,
            "error": (
                f"Unsafe training script filename '{remote_name}': it is run in a shell "
                "command on the cluster and its stem becomes the wandb artifact name, so "
                "it must match [A-Za-z0-9._-]+.py (no spaces or shell metacharacters). "
                "Rename it (e.g. via write_training_script's filename)."
            ),
        }
    if not _SAFE_PROBLEM_ID_RE.match(problem_id):
        return {
            "success": False,
            "error": (
                f"Unsafe problem_id '{problem_id}': it is interpolated into the training "
                "command, so it must match [A-Za-z0-9_-]+."
            ),
        }

    algorithm = local_path.stem
    # put_file expands a leading ~ against the remote home; the SLURM body uses
    # $HOME (bash-expanded at run time) so the command is cwd-independent.
    remote_upload = f"{_REMOTE_SCRIPT_DIR}/{remote_name}"
    remote_run = f"$HOME/training_scripts/{remote_name}"

    # Build the SLURM wrapper first -- pure, no side effects -- reusing the
    # shared env/module/venv preamble. Doing this before the upload keeps the
    # operation atomic: a generation failure can't strand an orphaned script on
    # the cluster with nothing returned to the agent.
    cfg = TrainingConfig(
        algorithm=algorithm,
        problem_id=problem_id,  # type: ignore[arg-type]  # tool takes a free-form str
        epochs=n_epochs,
        seed=seed,
    )
    slurm = _resolve_slurm_config(cfg)
    # Run from an isolated per-(algo, seed) dir under scratch (falling back to
    # $HOME if $SCRATCH is unset) so relative checkpoint/image writes don't
    # pollute the EngiOpt clone or collide with concurrent seeds.
    run_dir = f"${{SCRATCH:-$HOME}}/engiai_training/{algorithm}_seed{seed}"
    command = _training_command(remote_run, run_dir, problem_id, seed, n_epochs)
    slurm_script = _build_slurm_script(cfg, slurm, command)

    # Upload the candidate to the cluster.
    try:
        hpc = create_hpc_connection(host_alias)
        hpc.run_command(f"mkdir -p {_REMOTE_SCRIPT_DIR}")
        hpc.put_file(str(local_path), remote_upload)
    except Exception as e:
        return {
            "success": False,
            "error": f"Failed to upload training script to {host_alias}: {e}",
            "host_alias": host_alias,
        }

    # Persist the SLURM job locally, only after a successful upload.
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    slurm_file = output_dir / f"train_{algorithm}_{problem_id}_seed{seed}.slurm"
    slurm_file.write_text(slurm_script, encoding="utf-8")

    return {
        "success": True,
        "slurm_file": str(slurm_file),
        "remote_script": remote_run,
        "algorithm": algorithm,
        "command": command,
        "host_alias": host_alias,
        "message": (
            f"Uploaded {remote_name} to {host_alias}:{_REMOTE_SCRIPT_DIR} and wrote "
            f"SLURM job to {slurm_file}. Submit it with submit_slurm_job, then "
            f"monitor and evaluate_model(algorithm='{algorithm}', seed={seed})."
        ),
    }
