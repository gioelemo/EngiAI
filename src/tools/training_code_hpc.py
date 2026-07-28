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

This module also provides the rest of the HPC workflow:

  * :func:`validate_slurm_script` -- local structural sanity plus
    ``sbatch --test-only`` on the cluster (validates directives/resources
    without queuing the job).
  * :func:`dryrun_training_script` -- builds a *1-epoch* SLURM job, uploads, and
    submits it, returning the job id. A clean completion is the cheap signal
    that the full run will train (it exercises the real dataset load, a
    forward+backward pass, the checkpoint, and wandb logging).
  * :func:`diagnose_job_failure` -- pulls a finished job's SLURM state and
    ``.out``/``.err`` logs and matches them against common failure signatures
    (GPU OOM, missing dependency, tensor-shape bug, wandb/auth, walltime, ...).
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain_core.tools import tool

from config import config
from src.tools.algorithms import SUPPORTED_ALGORITHMS, canonical_algorithm
from src.tools.engiopt import (
    TrainingConfig,
    _build_slurm_script,
    _resolve_slurm_config,
)
from src.tools.hpc import create_hpc_connection
from src.tools.problems import harness_problem_id

if TYPE_CHECKING:
    from src.tools.connection import HPCConnection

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


def _training_command(  # noqa: PLR0913
    remote_script: str,
    run_dir: str,
    problem_id: str,
    seed: int,
    n_epochs: int,
    algorithm: str,
    wandb_project: str | None = None,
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

    ``--algo <algorithm>`` pins the run's ``args.algo`` to the *canonical*
    algorithm rather than letting it default to ``basename(__file__)`` (the
    timestamped candidate stem). The training file logs its wandb artifact as
    ``{problem_id}_{args.algo}_<type>``, and the eval companion downloads the
    canonical ``{problem_id}_{algorithm}_<type>:seed_{seed}`` -- without this
    override the two names diverge and ``evaluate_model`` scores a stale baseline
    artifact instead of the model this run trained.

    ``--track`` + ``--save-model`` are mandatory: the eval companion resolves the
    trained model from that wandb artifact, which only exists if training both
    tracked the run and saved the model. WANDB_ENTITY/WANDB_API_KEY are exported by
    the SLURM preamble (``_build_slurm_script``).

    ``--wandb-project`` (when ``wandb_project`` is set) pins the wandb PROJECT the
    artifact is logged to. It must be passed on the CLI, not left to the exported
    ``WANDB_PROJECT`` env var: the training script's explicit
    ``wandb.init(project=args.wandb_project)`` overrides the env var, so only the
    ``--wandb-project`` flag actually moves the project. This is what lets a scaled
    matrix give each (model, seed) cell its own project so ``seed_{seed}`` aliases
    can't clobber each other; the eval fetches from the same project.
    """
    cmd = (
        f"mkdir -p {run_dir} && cd {run_dir} && "
        f'python {remote_script} --problem-id "{problem_id}" --algo {algorithm} '
        f"--track --save-model --n-epochs {n_epochs} --seed {seed}"
    )
    if wandb_project:
        cmd += f' --wandb-project "{wandb_project}"'
    return cmd


def _prepare_training_slurm(  # noqa: PLR0913
    script_path: str,
    seed: int,
    n_epochs: int,
    problem_id: str,
    host_alias: str | None,
    *,
    slurm_prefix: str,
    wandb_project: str | None = None,
) -> tuple[dict[str, Any], HPCConnection | None]:
    """Validate, build, upload, and locally persist a training SLURM job.

    Shared by :func:`generate_training_slurm` (full run) and
    :func:`dryrun_training_script` (1-epoch smoke run); the only difference is
    ``n_epochs`` and the ``<slurm_prefix>_...`` local filename. On success the
    candidate is uploaded to the cluster and the SLURM file is written under
    ``outputs/``.

    Returns ``(result, hpc)``. ``result`` is the core dict (no caller-facing
    ``message`` -- each tool adds its own); failure dicts carry ``error``. ``hpc``
    is the open connection on success (so ``dryrun_training_script`` can reuse it
    for the submit instead of opening a second SSH session) and ``None`` on any
    failure.

    Build is done before the upload so a generation failure can't strand an
    orphaned script on the cluster.
    """
    local_path = Path(script_path)
    if not local_path.exists():
        return {
            "success": False,
            "error": f"Training script not found: {script_path}",
        }, None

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
        }, None
    if not _SAFE_PROBLEM_ID_RE.match(problem_id):
        return {
            "success": False,
            "error": (
                f"Unsafe problem_id '{problem_id}': it is interpolated into the training "
                "command, so it must match [A-Za-z0-9_-]+."
            ),
        }, None

    # Two distinct identities here, deliberately decoupled:
    #   * algorithm -- the canonical engiopt algorithm id. Pins the wandb artifact
    #     (via --algo) to {problem_id}_{canonical}_<type>, the exact name
    #     evaluate_model downloads. Fail loudly if the candidate isn't named after
    #     a supported algorithm rather than train an artifact eval can never find.
    #   * script_stem -- the *versioned* candidate stem (unique per
    #     write_training_script call). Keys the per-run cluster working dir and the
    #     local SLURM filename so concurrent runs of the same (algorithm, seed)
    #     don't race on local checkpoints/images or clobber each other's SLURM
    #     file (whose body embeds this run's versioned remote script path).
    algorithm = canonical_algorithm(local_path.stem)
    if algorithm is None:
        return {
            "success": False,
            "error": (
                f"Cannot derive a canonical engiopt algorithm from training-script "
                f"stem '{local_path.stem}'. Name the candidate "
                f"'<algo>_candidate.py' where <algo> is one of "
                f"{sorted(SUPPORTED_ALGORITHMS)} (e.g. 'cgan_cnn_2d_candidate.py' or "
                f"'diffusion_2d_cond_candidate.py') so its wandb artifact "
                f"({problem_id}_<algo>_<type>) matches what evaluate_model downloads."
            ),
        }, None
    script_stem = local_path.stem
    # put_file expands a leading ~ against the remote home; the SLURM body uses
    # $HOME (bash-expanded at run time) so the command is cwd-independent.
    remote_upload = f"{_REMOTE_SCRIPT_DIR}/{remote_name}"
    remote_run = f"$HOME/training_scripts/{remote_name}"

    cfg = TrainingConfig(
        algorithm=algorithm,
        problem_id=problem_id,  # type: ignore[arg-type]  # tool takes a free-form str
        epochs=n_epochs,
        seed=seed,
    )
    slurm = _resolve_slurm_config(cfg)
    # Run from an isolated per-(script, seed) dir under scratch (falling back to
    # $HOME if $SCRATCH is unset) so relative checkpoint/image writes don't pollute
    # the EngiOpt clone or collide across concurrent runs. Keyed on the versioned
    # script_stem (not the canonical algorithm) so two runs of the same
    # (algorithm, seed) get separate working dirs.
    run_dir = f"${{SCRATCH:-$HOME}}/engiai_training/{script_stem}_seed{seed}"
    command = _training_command(
        remote_run, run_dir, problem_id, seed, n_epochs, algorithm, wandb_project
    )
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
        }, None

    # Persist the SLURM job locally, only after a successful upload.
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Local SLURM filename keyed on the versioned script_stem so concurrent
    # same-(algorithm, seed) generations don't overwrite each other's file.
    slurm_file = (
        output_dir / f"{slurm_prefix}_{script_stem}_{problem_id}_seed{seed}.slurm"
    )
    slurm_file.write_text(slurm_script, encoding="utf-8")

    return {
        "success": True,
        "slurm_file": str(slurm_file),
        "remote_script": remote_run,
        # Canonical id -- the agent passes this to evaluate_model, which resolves
        # the {problem_id}_{canonical}_<type> artifact this run trained.
        "algorithm": algorithm,
        "command": command,
        "host_alias": host_alias,
    }, hpc


@tool
def generate_training_slurm(
    script_path: str,
    seed: int = 1,
    n_epochs: int = 100,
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

    The returned ``algorithm`` is the *canonical* engiopt algorithm inferred from
    the candidate's filename stem (e.g. ``cgan_cnn_2d_candidate_<ts>.py`` ->
    ``cgan_cnn_2d``). The run is launched with ``--algo <canonical>`` so its wandb
    artifact is ``{problem_id}_{canonical}_<type>`` -- the exact name
    ``evaluate_model`` downloads. Pass the returned ``algorithm`` to
    ``evaluate_model`` so it resolves the artifact this run trained. A candidate
    not named after a supported algorithm is rejected here (rather than training an
    artifact ``evaluate_model`` could never find).

    Args:
        script_path: Path to the local candidate training ``.py`` (typically from
            ``write_training_script``).
        seed: Random seed for the run; also the wandb artifact's ``seed_{seed}``
            alias (default: 1).
        n_epochs: Number of training epochs (default: 100, matching the official
            engibench/engiopt baselines the benchmark compares against).
        problem_id: EngiBench problem identifier (default: ``beams2d``).
        host_alias: SSH host alias from ``~/.ssh/config``. Defaults to
            ``HPC_HOST_ALIAS`` from the environment.

    Returns:
        On success: ``{success: True, slurm_file, remote_script, algorithm,
        command, host_alias, message}``. On failure (missing file or SSH/upload
        error): ``{success: False, error, ...}``.
    """
    # Harness lever: bind the run to the registered benchmark's problem so a
    # problem-agnostic prompt still trains on the right problem. Unset -> the
    # tool/agent-supplied value (default beams2d).
    problem_id = harness_problem_id(problem_id)
    # Smoke/CI lever: cap the full-run epoch count without editing the prompt or the
    # agent's choice. Unset -> the agent-provided n_epochs (default 100 -- the budget
    # the official baselines use, matching the previous paper's HPC benchmark). The
    # 1-epoch dryrun path (which calls _prepare_training_slurm directly) is unaffected.
    # A malformed value is ignored (warn + keep n_epochs) rather than crashing mid-run.
    _epoch_override = os.getenv("TRAINING_CODE_EPOCHS")
    if _epoch_override is not None:
        try:
            n_epochs = int(_epoch_override)
        except ValueError:
            logger.warning(
                "Ignoring non-integer TRAINING_CODE_EPOCHS=%r; using n_epochs=%d",
                _epoch_override,
                n_epochs,
            )
    # Matrix isolation lever: unset -> the training script's default wandb project
    # ("engiopt"). Set (e.g. "engiopt-t6-gpt") -> passed as --wandb-project so this
    # cell's artifacts land in their own project and can't clobber another cell's
    # seed_{seed} alias. The eval side (evaluate_model) reads the SAME env var, so
    # producer and consumer resolve the same project. Tier-agnostic: every tier's
    # script keeps wandb.init(project=args.wandb_project) (preserved code / T6 harness).
    _wandb_project_override = os.getenv("TRAINING_CODE_WANDB_PROJECT") or None
    result, _ = _prepare_training_slurm(
        script_path,
        seed,
        n_epochs,
        problem_id,
        host_alias,
        slurm_prefix="train",
        wandb_project=_wandb_project_override,
    )
    if not result["success"]:
        return result

    result["message"] = (
        f"Uploaded {Path(script_path).name} to {result['host_alias']}:"
        f"{_REMOTE_SCRIPT_DIR} and wrote SLURM job to {result['slurm_file']}. "
        f"Submit it with submit_slurm_job, then monitor and "
        f"evaluate_model(algorithm='{result['algorithm']}', seed={seed})."
    )
    return result


# Where validate_slurm_script stages a copy for `sbatch --test-only`, kept out
# of ~/slurm_jobs so it never collides with a real queued job's script.
_REMOTE_VALIDATE_DIR = "~/.engiai_slurm_validate"


def _slurm_sanity(text: str) -> list[str]:
    """Return structural problems with a SLURM script (empty list == OK).

    A cheap local guard before paying for an SSH round-trip: catches an empty,
    truncated, or non-SLURM file.
    """
    issues: list[str] = []
    if not text.lstrip().startswith("#!"):
        issues.append("missing shebang (e.g. `#!/bin/bash`) on the first line")
    if "#SBATCH" not in text:
        issues.append("no `#SBATCH` directives found")
    # Look for a real `python` invocation, ignoring comment lines so a `# python`
    # mention can't satisfy the check. (Our generated command runs python after
    # `mkdir ... && cd ... &&`, so a line-anchored `^python` check would miss it.)
    if not any(
        re.search(r"\bpython\b", line)
        for line in text.splitlines()
        if not line.lstrip().startswith("#")
    ):
        issues.append("no `python` command found -- the job would train nothing")
    return issues


@tool
def validate_slurm_script(
    slurm_file: str, host_alias: str | None = None
) -> dict[str, Any]:
    """Validate a SLURM script locally and with ``sbatch --test-only`` on HPC.

    Runs before submitting a real job. Two checks:

      1. **sanity** (local) -- the file has a shebang, ``#SBATCH`` directives,
         and a ``python`` command. A failure here short-circuits (no SSH).
      2. **test_only** (cluster) -- uploads the script to a scratch validate dir
         and runs ``sbatch --test-only``, which checks the directives/resources
         and reports when the job *would* start, without ever queuing it.

    Args:
        slurm_file: Path to a local ``.slurm`` script (e.g. from
            ``generate_training_slurm``).
        host_alias: SSH host alias; defaults to ``HPC_HOST_ALIAS`` from the env.

    Returns:
        Always the same shape: ``{success, checks, host_alias, message}``.
        ``success`` is True iff every check passed. ``checks`` maps a check name
        to ``{"ok": bool, "detail": str}``; the set depends on how far validation
        got -- a missing file reports only ``file_found``, a structural problem
        only ``sanity``, and a full run both ``sanity`` and ``test_only``. Iterate
        ``checks`` rather than assuming a fixed key set.
    """
    if host_alias is None:
        host_alias = config.hpc_host_alias

    path = Path(slurm_file)
    if not path.exists():
        return {
            "success": False,
            "checks": {
                "file_found": {
                    "ok": False,
                    "detail": f"SLURM file not found: {slurm_file}",
                }
            },
            "host_alias": host_alias,
            "message": f"SLURM file not found: {slurm_file}",
        }

    text = path.read_text(encoding="utf-8")
    issues = _slurm_sanity(text)
    if issues:
        return {
            "success": False,
            "checks": {"sanity": {"ok": False, "detail": "; ".join(issues)}},
            "host_alias": host_alias,
            "message": f"SLURM script is structurally invalid: {'; '.join(issues)}",
        }

    remote = f"{_REMOTE_VALIDATE_DIR}/{path.name}"
    hpc = None
    try:
        hpc = create_hpc_connection(host_alias)
        hpc.run_command(f"mkdir -p {_REMOTE_VALIDATE_DIR}")
        hpc.put_file(str(path), remote)
        # run_command raises on a non-zero exit; sbatch --test-only exits
        # non-zero (with `sbatch: error: ...` on stderr) for an invalid script,
        # so a raise here *is* the validation failure, not a tool error.
        test_detail = hpc.run_command(f"sbatch --test-only {remote}")
        test_ok = True
    except Exception as e:
        test_ok = False
        test_detail = str(e)
    finally:
        # The staged copy was only needed for --test-only; remove it so the
        # validate dir doesn't accumulate stale scripts. Best-effort: a cleanup
        # failure must not change the validation verdict.
        if hpc is not None:
            with contextlib.suppress(Exception):
                hpc.run_command(f"rm -f {remote}")

    checks = {
        "sanity": {"ok": True, "detail": "shebang + #SBATCH + python command present"},
        "test_only": {"ok": test_ok, "detail": test_detail},
    }
    return {
        "success": test_ok,
        "checks": checks,
        "host_alias": host_alias,
        "message": (
            "SLURM script validated -- sbatch --test-only accepted it."
            if test_ok
            else f"sbatch --test-only rejected the script: {test_detail}"
        ),
    }


@tool
def dryrun_training_script(
    script_path: str,
    seed: int = 1,
    problem_id: str = "beams2d",
    host_alias: str | None = None,
) -> dict[str, Any]:
    """Submit a 1-epoch training job to catch runtime errors before the full run.

    Builds a SLURM job exactly like ``generate_training_slurm`` but with
    ``--n-epochs 1``, uploads the candidate, and ``sbatch``-es it. A clean
    completion is the cheap end-to-end signal that the full run will train: it
    exercises the real dataset load, a forward+backward pass, the checkpoint, and
    wandb logging -- failures a local check can't see (kernel/shape bugs that
    only fire on real data, missing cluster deps, CUDA issues, wandb auth).

    The job runs asynchronously. Monitor it with ``monitor_job_until_complete``;
    a ``COMPLETED`` state means proceed to the full ``generate_training_slurm`` +
    ``submit_slurm_job`` run, and a failure can be inspected with
    ``diagnose_job_failure``.

    Args:
        script_path: Path to the local candidate training ``.py``.
        seed: Random seed (default: 1).
        problem_id: EngiBench problem identifier (default: ``beams2d``).
        host_alias: SSH host alias; defaults to ``HPC_HOST_ALIAS`` from the env.

    Returns:
        On success: ``{success: True, job_id, slurm_file, algorithm, remote_script,
        host_alias, message}``. On failure: ``{success: False, error, ...}``.
    """
    # Harness lever: bind the run to the registered benchmark's problem (see
    # generate_training_slurm). Unset -> the tool/agent-supplied value.
    problem_id = harness_problem_id(problem_id)
    result, hpc = _prepare_training_slurm(
        script_path,
        seed,
        n_epochs=1,
        problem_id=problem_id,
        host_alias=host_alias,
        slurm_prefix="dryrun",
    )
    if not result["success"] or hpc is None:
        return result

    # Submit the 1-epoch job on the same connection _prepare used for the upload
    # (avoids a second SSH handshake). submit_job ships the .slurm and sbatch-es it.
    try:
        job_id = hpc.submit_job(result["slurm_file"])
    except Exception as e:
        return {
            "success": False,
            "error": f"1-epoch dryrun built but submission failed: {e}",
            "slurm_file": result["slurm_file"],
            "host_alias": result["host_alias"],
        }

    result["job_id"] = job_id
    result["message"] = (
        f"1-epoch dryrun submitted as job {job_id}. Monitor with "
        f"monitor_job_until_complete; a COMPLETED state means the full run should "
        f"train -- proceed to generate_training_slurm + submit_slurm_job. On "
        f"failure, run diagnose_job_failure(job_id='{job_id}')."
    )
    return result


# SLURM job ids are integers, optionally with an array-task suffix (e.g. 123_4).
# Validated before interpolation into sacct/tail shell commands.
_JOB_ID_RE = re.compile(r"^\d+(_\d+)?$")

# remote_dir is also interpolated into the tail shell command, so restrict it to
# plain path characters -- no `$`, spaces, or other metacharacters that could
# inject (e.g. `$(...)`, `; rm -rf ~`). Same validate-don't-escape stance as the
# filename/problem_id guards above.
_SAFE_REMOTE_DIR_RE = re.compile(r"^[A-Za-z0-9._~/-]+$")

# (category, pattern, suggestion) matched line-by-line against the job logs.
_FAILURE_SIGNATURES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "gpu_oom",
        # `cuda.OutOfMemoryError` (i.e. torch.cuda.*) only -- a bare
        # OutOfMemoryError / MemoryError can be CPU RAM, which is host_oom, not GPU.
        re.compile(
            r"CUDA out of memory|CUDA error: out of memory|cuda\.OutOfMemoryError"
        ),
        "GPU ran out of memory: reduce batch_size, or request a larger GPU via SLURM_GPUS.",
    ),
    (
        "missing_dependency",
        re.compile(r"ModuleNotFoundError|ImportError"),
        "A package is missing from the cluster venv -- re-run setup_engiopt_remote.sh "
        "or add the dependency to the venv.",
    ),
    (
        "shape_mismatch",
        re.compile(
            r"size mismatch|shape.*invalid|Kernel size can't be greater|"
            r"mat1 and mat2 shapes|must match the size|Expected.*but got"
        ),
        "A tensor-shape bug in the model -- re-check generator/discriminator dims with "
        "validate_training_script before resubmitting.",
    ),
    (
        "wandb",
        re.compile(
            r"wandb: ERROR|wandb\.errors|api_key.*not.*config|Permission denied.*wandb"
        ),
        "wandb auth/logging problem -- verify WANDB_API_KEY (and entity/project) are set.",
    ),
    (
        "missing_file",
        re.compile(r"FileNotFoundError|No such file or directory"),
        "A referenced file or dataset is missing on the cluster.",
    ),
]


def _diagnose_logs(state: str | None, log_text: str) -> list[dict[str, str]]:
    """Match a finished job's SLURM state + logs against known failure modes.

    Pure (no SSH) so it is unit-testable. Returns an ordered list of
    ``{category, evidence, suggestion}``; empty means no known signature matched.
    """
    lines = log_text.splitlines()
    diagnoses: list[dict[str, str]] = []
    state_u = (state or "").upper()

    if "TIMEOUT" in state_u:
        diagnoses.append(
            {
                "category": "walltime",
                "evidence": f"SLURM state {state}",
                "suggestion": "Job hit its time limit -- raise SLURM_TIME or reduce n_epochs.",
            }
        )
    if "OUT_OF_MEMORY" in state_u or any("oom-kill" in ln.lower() for ln in lines):
        diagnoses.append(
            {
                "category": "host_oom",
                "evidence": (state or "")
                if "OUT_OF_MEMORY" in state_u
                else "oom-kill event in logs",
                "suggestion": "Host RAM exceeded -- raise SLURM_MEM_PER_CPU or lower batch_size/n_cpu.",
            }
        )

    for category, pattern, suggestion in _FAILURE_SIGNATURES:
        for ln in lines:
            if pattern.search(ln):
                diagnoses.append(
                    {
                        "category": category,
                        "evidence": ln.strip()[:300],
                        "suggestion": suggestion,
                    }
                )
                break

    if not diagnoses and any("Traceback (most recent call last)" in ln for ln in lines):
        tail = [ln.strip() for ln in lines if ln.strip()][-4:]
        diagnoses.append(
            {
                "category": "python_exception",
                "evidence": " | ".join(tail),
                "suggestion": "Unrecognised Python exception -- inspect the traceback in log_excerpt.",
            }
        )
    return diagnoses


@tool
def diagnose_job_failure(
    job_id: str,
    host_alias: str | None = None,
    remote_dir: str = "~/slurm_jobs",
) -> dict[str, Any]:
    """Diagnose why a finished SLURM training job failed.

    Pulls the job's final SLURM state + exit code (``sacct``) and the tail of its
    ``.out``/``.err`` logs, then matches them against common failure signatures
    (GPU OOM, missing dependency, tensor-shape bug, wandb/auth, walltime, host
    OOM, missing file, or a generic Python traceback) and returns the likely
    cause(s) with a suggested fix for each.

    Args:
        job_id: SLURM job id of the failed job (e.g. from ``submit_slurm_job`` or
            ``dryrun_training_script``).
        host_alias: SSH host alias; defaults to ``HPC_HOST_ALIAS`` from the env.
        remote_dir: Directory holding the job's SLURM ``.out``/``.err`` files
            (default: ``~/slurm_jobs``, where ``submit_slurm_job`` runs jobs).

    Returns:
        ``{success: True, job_id, state, exit_code, diagnoses, likely_cause,
        log_excerpt, host_alias, message}``. ``success`` reports whether the
        *diagnosis ran* (not whether the job passed); ``diagnoses`` is a list of
        ``{category, evidence, suggestion}``. On an SSH error: ``{success:
        False, error, ...}``.
    """
    if not _JOB_ID_RE.match(job_id):
        return {
            "success": False,
            "error": f"Invalid job id '{job_id}': expected a number (optionally with an _array suffix).",
        }
    if not _SAFE_REMOTE_DIR_RE.match(remote_dir):
        return {
            "success": False,
            "error": (
                f"Unsafe remote_dir '{remote_dir}': it is interpolated into a shell "
                "command on the cluster, so it must match [A-Za-z0-9._~/-]+ (no spaces, "
                "$, or other shell metacharacters)."
            ),
        }

    if host_alias is None:
        host_alias = config.hpc_host_alias

    try:
        hpc = create_hpc_connection(host_alias)
        sacct = hpc.run_command(
            f"sacct -j {job_id} --format=State,ExitCode --noheader --parsable2 "
            f"2>/dev/null | head -1 || true"
        )
        log_text = hpc.run_command(
            f"{{ tail -n 400 {remote_dir}/engiopt_*_{job_id}.err 2>/dev/null; "
            f"echo '----- STDOUT -----'; "
            f"tail -n 100 {remote_dir}/engiopt_*_{job_id}.out 2>/dev/null; }} || true"
        )
    except Exception as e:
        return {
            "success": False,
            "error": f"Failed to fetch job logs from {host_alias}: {e}",
            "job_id": job_id,
            "host_alias": host_alias,
        }

    state: str | None = None
    exit_code: str | None = None
    if sacct:
        state, _, exit_code = sacct.partition("|")
        state = state.strip() or None
        exit_code = exit_code.strip() or None

    diagnoses = _diagnose_logs(state, log_text)
    likely_cause = diagnoses[0]["category"] if diagnoses else None

    if diagnoses:
        message = (
            f"Job {job_id} (state {state or 'unknown'}): likely cause "
            f"'{likely_cause}'. {diagnoses[0]['suggestion']}"
        )
    else:
        message = (
            f"Job {job_id} (state {state or 'unknown'}): no known failure signature "
            f"matched. It may still be running, or its logs weren't found under "
            f"{remote_dir}. Inspect log_excerpt."
        )

    return {
        "success": True,
        "job_id": job_id,
        "state": state,
        "exit_code": exit_code,
        "diagnoses": diagnoses,
        "likely_cause": likely_cause,
        "log_excerpt": log_text[-2000:],
        "host_alias": host_alias,
        "message": message,
    }
