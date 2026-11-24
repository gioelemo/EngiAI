"""Local-testable tools for the training-code-generation workflow.

The training-code-generation benchmark (``benchmarks/problems/training_code_beams2d``)
asks an agent to fill the blanked regions of a GAN training file, then train and
evaluate it on the Euler HPC cluster. Two of the workflow's steps run entirely
locally -- no SSH, no SLURM -- and so live here:

  * :func:`write_training_script` -- persist the agent's filled-in training code
    to a file the downstream Euler tools (a follow-up PR) can transfer and submit.
  * :func:`validate_training_script` -- the local gate before anything is shipped
    to the cluster. It runs, in order:
        1. a syntax check (``compile``),
        2. the four cross-file contracts (via ``contract_validator``:
           ``Generator`` symbol, constructor signature, ``"generator"``
           checkpoint key, ``_generator`` wandb artifact name),
        3. an algorithm-family check -- the generator must be *convolutional*
           (the ``cgan_cnn_2d`` family), not a pure MLP, a failure mode
           smaller models fall into, and
        4. a generator forward pass with the beams2d tensor shapes. Construction
           succeeding (contract 2) does not mean ``forward`` runs: a transposed-conv
           kernel larger than its input feature map only blows up at call time, and
           ``py_compile`` / a construct-only check both miss it. The forward pass
           catches it before a multi-hour Euler job does.

The Euler-dependent tools (generate a SLURM wrapper for the custom file,
validate the SLURM script, dry-run it, diagnose a failed job) come in a
follow-up PR -- they need an SSH connection and so can't be unit-tested without
a cluster.

This module imports ``contract_validator`` from ``benchmarks/``. That is a
deliberate (if unusual) ``src -> benchmarks`` reference: the cross-file contracts
are the single source of truth for what a *valid* beams2d cGAN training file
looks like, and duplicating them here would let the two copies drift.
"""

from __future__ import annotations

import ast
import contextlib
import datetime
import itertools
import logging
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain_core.tools import tool

from src.tools.algorithms import canonical_algorithm
from src.tools.problems import harness_problem_id

if TYPE_CHECKING:
    from benchmarks.shared.algorithm_contracts import AlgorithmContract
    from benchmarks.shared.problem_contracts import ProblemContract

# ``torch`` (~0.6 s) and ``benchmarks.shared.*`` (~1.0 s: contract_validator and
# family_handlers import torch, problem_contracts introspects -- and
# *instantiates* -- every engibench problem at import) are imported lazily
# inside the two functions that need them. This module is on the startup path of
# every agent (SupervisorAgent -> HPCAgent), but nothing here is needed until a
# training script is actually validated. Both deferred imports happen inside
# ``validate_training_script`` / ``_check_family_and_forward``, which already
# convert every failure into a structured result, so an ImportError surfaces the
# same way a validation failure does rather than crashing startup.

logger = logging.getLogger(__name__)

# Default directory for agent-produced training scripts. Kept separate from the
# top-level ``outputs/`` clutter (STL files, SLURM scripts) so a run's candidate
# files are easy to find and transfer to Euler.
_SCRIPT_DIR = Path("outputs") / "training_scripts"

# Per-process monotonic counter for uniqueness within the same millisecond.
# `itertools.count()` is thread-safe in CPython (each `next()` is atomic under
# the GIL) and -- unlike a ContextVar -- persists across LangChain @tool
# invocations, which run each call inside a copied context where ContextVar
# mutations don't propagate back out.
_TRAINING_SCRIPT_COUNTER = itertools.count()

# `subdir` is part of a filesystem path, so reject anything that could path-
# traverse (``..``, ``/``, ``\``) or hide spaces. Same plain-identifier pattern
# the rest of the workflow uses (training_code_hpc._SAFE_PROBLEM_ID_RE).
_SAFE_SUBDIR_RE = re.compile(r"^[A-Za-z0-9_-]+$")


# Maximum attempts to allocate a unique versioned path before giving up. With
# the per-call counter from _versioned_training_path advancing on every miss,
# a free name is almost always the very next attempt; the cap guards against
# a pathological race where many processes start in the same millisecond.
_VERSIONED_WRITE_MAX_ATTEMPTS = 10


def _looks_incomplete(code: str) -> str | None:
    """Return why ``code`` is an abbreviation rather than a full script, else ``None``.

    ``write_training_script`` persists ``code`` VERBATIM -- it has no diff/patch
    affordance -- so when a model tries to save tokens by sending an abbreviation
    instead of re-emitting the whole file, a junk file lands on disk and the agent
    churns. Two observed forms (smaller models do this):

    * a natural-language placeholder line, e.g. ``<previous script with
      num_workers=0>`` -- the whole "file" is one ``<...>`` line.
    * a structurally-complete file whose class/function bodies are stubbed with a
      bare ``...`` ellipsis -- *syntactically valid*, so a syntax check misses it;
      caught by the AST scan.

    Conservative by design: neither pattern occurs in a real engiopt-derived
    training file (no whole-line ``<...>`` placeholders, no ``...``-only bodies),
    so a genuine candidate is not rejected -- only an abbreviation is. We do NOT
    gate on length: that would false-positive on small valid files and the two
    pattern checks already catch the observed failure modes.
    """
    for ln in code.splitlines():
        stripped = ln.strip()
        if re.fullmatch(r"<[^<>]{3,}>", stripped):
            return f"line {stripped!r} is a placeholder, not code"
    with contextlib.suppress(SyntaxError):
        for node in ast.walk(ast.parse(code)):
            if not isinstance(
                node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
            ):
                continue
            body = node.body
            if (
                len(body) == 1
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and body[0].value.value is Ellipsis
            ):
                return f"`{node.name}` has a stub body (`...`); its implementation is missing"
    return None


def _write_versioned_atomic(code: str, stem: str, subdir: str | None) -> Path:
    """Write ``code`` to a freshly-versioned path using exclusive-create.

    ``itertools.count()`` is per-process, so two processes that happen to start
    writing within the same millisecond can both produce
    ``<stem>_<TS>_<MS>_0.py`` and race on the same path. ``Path.open("x")`` is
    the POSIX atomic create-or-fail primitive; on ``FileExistsError`` we retry
    with a fresh counter from ``_versioned_training_path``, which is unique
    unless we are maximally unlucky.

    Raises ``RuntimeError`` if a unique path can't be allocated within
    ``_VERSIONED_WRITE_MAX_ATTEMPTS`` tries (a degenerate hot loop -- the
    caller surfaces it as a structured failure).
    """
    last_error: FileExistsError | None = None
    for _ in range(_VERSIONED_WRITE_MAX_ATTEMPTS):
        path = _versioned_training_path(stem, subdir=subdir)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x", encoding="utf-8") as f:
                f.write(code)
        except FileExistsError as exc:
            last_error = exc
            continue
        else:
            return path
    raise RuntimeError(
        f"Could not allocate a unique versioned path for stem={stem!r} "
        f"after {_VERSIONED_WRITE_MAX_ATTEMPTS} attempts (last: {last_error})"
    )


def _versioned_training_path(stem: str, subdir: str | None = None) -> Path:
    """Build a unique versioned filename for a training script.

    Returns ``outputs/training_scripts[/<subdir>]/<stem>_<YYYYMMDD_HHMMSS>_<ms:03d>_<counter>.py``.
    Every call yields a distinct path -- no write_training_script invocation
    overwrites a prior one, so each agent iteration is preserved on disk for
    audit / debugging (matching what stl_export does for design outputs).

    When ``subdir`` is given, the file lands in a per-group subdirectory --
    useful for the ``training_code_*`` benchmarks where the agent can pass the
    prompt's ``prompt_style`` (e.g. ``t2-terse`` / ``t3-verbose``) to group
    iterations by tier x verbosity in the audit trail.

    The full timestamped stem flows through to ``generate_training_slurm`` as
    the algorithm name, and from there to the wandb artifact
    (``{problem_id}_{algorithm}_generator``), making each write uniquely
    identifiable end-to-end across the workflow.
    """
    # UTC, not local: monotonic across DST boundaries and consistent when a
    # script is written on one machine (dev) and inspected from another
    # (cluster login node). The mild readability cost vs local time is worth
    # an unambiguous audit-trail sort.
    now = datetime.datetime.now(datetime.UTC)
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    ms = now.microsecond // 1000
    counter = next(_TRAINING_SCRIPT_COUNTER)
    directory = _SCRIPT_DIR / subdir if subdir else _SCRIPT_DIR
    return directory / f"{stem}_{timestamp}_{ms:03d}_{counter}.py"


# Batch size for the forward-pass smoke test. Two is enough to exercise the
# batch dimension without the memory of a real batch.
_FORWARD_BATCH = 2

# Wall-clock limit for the local 1-epoch dryrun subprocess. A clean beams2d
# cGAN candidate finishes one epoch on Linux CPU in ~30-60s; the limit is
# generous (10 min) to absorb a cold HF dataset download, slow disks, or a Mac
# dev machine where MPS bilinear-backward falls back to CPU (much slower than
# native CPU due to per-step MPS<->CPU data movement).
_LOCAL_DRYRUN_TIMEOUT_S = 600

# --sample-interval for the dryrun: far beyond the batches in one epoch, so the
# B7 image grid fires on the first batch (batches_done == 0 is a multiple of any
# interval) and never again. It used to be 1, which at --batch-size 4 rendered a
# 25-design matplotlib grid after every one of beams2d's 970 batches: 423 s of a
# 457 s CPU dryrun was plotting (34 s without it), and on CI runners the dryrun
# passed the timeout above.
_DRYRUN_SAMPLE_INTERVAL = 10**9


def _compile_check(src: str, path: Path) -> tuple[bool, str]:
    """Return ``(ok, detail)`` from compiling ``src`` (no execution)."""
    try:
        compile(src, str(path), "exec")
    except SyntaxError as e:
        return False, f"{type(e).__name__}: {e}"
    return True, "compiles without syntax errors"


def _check_family_and_forward(  # noqa: PLR0913, PLR0911, PLR0912 -- one return per failure mode by design
    mod: Any,
    *,
    latent_dim: int | None = None,
    n_conds: int | None = None,
    design_shape: tuple[int, ...] | None = None,
    contract: AlgorithmContract | None = None,
    problem: ProblemContract | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the family check and the primary-model forward pass on an imported module.

    Returns ``(family_result, forward_result)``, each a serialisable dict with at
    least ``{"ok": bool, "detail": str}``. The primary model is constructed once
    and shared by both checks. Construction failure surfaces in *both* results
    (the family check can't introspect a model that won't build, and the forward
    pass can't run it).

    The construction + forward + architecture-sanity rules are
    family-specific. :func:`benchmarks.shared.family_handlers.get_handler`
    picks the right :class:`FamilyHandler` for ``contract``; this function
    orchestrates the handler calls and the family-agnostic output-shape
    check (reshape into ``problem.design_shape``). A family without a
    handler raises ``NotImplementedError`` -- today only cgan_bezier
    (which is excluded from the manifest).

    ``problem`` supplies the default ``n_conds`` and ``design_shape``;
    pass explicit ``n_conds=`` / ``design_shape=`` to override
    (synthesised problem contracts honour those instead of mutating the
    default ``DEFAULT_PROBLEM`` -- the existing CLI uses this).

    ``latent_dim`` / ``contract`` / ``problem`` default to ``None``, resolved
    below to ``PROBE_LATENT_DIM`` / ``DEFAULT_CONTRACT`` / ``DEFAULT_PROBLEM``.
    They are sentinels rather than literal defaults only so that importing this
    module does not import ``benchmarks.shared`` (and through it torch and
    engibench); the effective values are unchanged.
    """
    import torch as th  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415

    from benchmarks.shared.contract_validator import (  # noqa: PLC0415
        DEFAULT_CONTRACT,
        DEFAULT_PROBLEM,
        PROBE_LATENT_DIM,
    )
    from benchmarks.shared.family_handlers import get_handler  # noqa: PLC0415
    from benchmarks.shared.problem_contracts import ProblemContract  # noqa: PLC0415

    if latent_dim is None:
        latent_dim = PROBE_LATENT_DIM
    if contract is None:
        contract = DEFAULT_CONTRACT
    if problem is None:
        problem = DEFAULT_PROBLEM

    # Build the effective problem on the fly when the caller overrode
    # n_conds / design_shape so the handler sees a self-consistent contract.
    if n_conds is not None or design_shape is not None:
        problem = ProblemContract(
            problem_id=problem.problem_id,
            design_shape=design_shape
            if design_shape is not None
            else problem.design_shape,
            n_conds=n_conds if n_conds is not None else problem.n_conds,
        )

    handler = get_handler(contract)

    class_name = contract.class_names[contract.primary_model_type]
    model_cls = getattr(mod, class_name, None)
    if model_cls is None:
        skip = {"ok": False, "detail": f"skipped: no {class_name} symbol"}
        return dict(skip), dict(skip)

    try:
        gen = handler.construct(model_cls, latent_dim=latent_dim, problem=problem)
    except Exception as e:
        err = {
            "ok": False,
            "detail": f"{class_name} construction failed: {type(e).__name__}: {e}",
        }
        return dict(err), dict(err)

    # The family + forward checks introspect (`gen.modules()`) and run
    # (`gen.eval()`, `gen(...)`) the model, all of which assume a
    # torch.nn.Module. A candidate whose primary class constructs to something
    # else (a plain object, a factory returning a dict) would otherwise raise
    # AttributeError here and crash the validator instead of failing cleanly.
    if not isinstance(gen, nn.Module):
        err = {
            "ok": False,
            "detail": (
                f"{class_name}(...) constructed but is not a torch.nn.Module "
                f"(got {type(gen).__name__}); the eval companion trains and samples "
                f"it as a Module."
            ),
        }
        return dict(err), dict(err)

    gen.eval()

    # Architecture sanity is family-specific -- delegate to the handler.
    family_ok, family_detail, family_extras = handler.family_check(gen)
    family = {"ok": family_ok, "detail": family_detail, **family_extras}

    # Forward pass: construction succeeding does not mean forward runs. Catches
    # the kernel-larger-than-feature-map class of bug that only raises at call
    # time. The handler knows the right (z[, c]) shapes for its family.
    try:
        out = handler.forward(
            gen, batch_size=_FORWARD_BATCH, latent_dim=latent_dim, problem=problem
        )
    except Exception as e:
        forward = {
            "ok": False,
            "detail": (
                f"generator forward pass raised {type(e).__name__}: {e}. "
                "Construction succeeded but the layers don't compose -- commonly a "
                "transposed-conv kernel larger than its input feature map, or a "
                "mismatched latent rank (spatial-z model fed a flat z, or vice versa)."
            ),
        }
        return family, forward

    # A generator that returns a tuple/list/dict (a common PyTorch slip) would
    # blow up the shape checks below. Report a clean forward failure -- and
    # crucially preserve the (already-computed) family result -- rather than
    # letting it raise into the caller's backstop, which would blank both.
    if not isinstance(out, th.Tensor):
        forward = {
            "ok": False,
            "detail": (
                f"generator forward pass returned {type(out).__name__}, "
                "expected a single torch.Tensor reshapeable to (batch, *design_shape)."
            ),
        }
        return family, forward

    # design_shape may have been overridden via the kwarg path; pull the
    # canonical value off the (possibly-rebuilt) problem contract so the
    # shape-check messages match what the handler ran.
    design_shape = problem.design_shape

    # PixelCNN++ is autoregressive: its forward returns mixture-of-logistics
    # distribution parameters with shape (B, 3*nr_logistic_mix, H, W), NOT a
    # design sample. engiopt's evaluator samples pixel-by-pixel via an
    # iterative loop (PixelCNNpp2D._sample in
    # engiopt/generators/pixel_cnn_pp_2d/adapter.py), then Generator.sample
    # reshapes the post-sampling tensor to design_shape -- the raw forward
    # output cannot satisfy the numel == B * prod(design_shape) invariant by
    # construction. Skip the numel check for this family; the family_check
    # (DownShifted* masked convs), Tensor-type, and batch-dim guards above
    # already catch the bug classes the numel check was designed to catch (the
    # evaluator's design-shape reshape is the *post-sampling* step, not a
    # constraint on the model's forward output).
    if contract.family == "pixelcnn":
        forward = {
            "ok": True,
            "detail": (
                f"forward pass produced output shape {tuple(out.shape)} "
                "(PixelCNN++ mixture-of-logistics distribution parameters; "
                "design-shape reshape happens after autoregressive sampling "
                "in the eval companion, not on the raw forward output)."
            ),
            "output_shape": list(out.shape),
        }
        return family, forward

    # engiopt's evaluator does `designs.reshape(n, *self.design_shape)` for every
    # model (Generator.sample in engiopt/core.py; evaluate_cgan_cnn_2d.py did the
    # same before EngiOpt PR #75). That pins both the batch dim and the per-sample
    # element count: every sample must hold exactly `prod(design_shape)` values.
    # Computing the product (rather than special-casing 2D as H*W) keeps the
    # check correct for 3D (e.g. heatconduction3d's (51, 51, 51)) and 1D (e.g.
    # power_electronics's (20,)) problems. Reshapeability (vs. just-spatial
    # checks) also catches an out_channels != 1 generator -- a (B, 3, 50, 100)
    # output has the right spatial dims but 3x too many values per sample, so
    # the eval's reshape would crash on the cluster.
    values_per_sample = 1
    for d in design_shape:
        values_per_sample *= d
    shape_str = ", ".join(str(d) for d in design_shape)
    batch_ok = bool(out.shape) and out.shape[0] == _FORWARD_BATCH
    if batch_ok and out.numel() == _FORWARD_BATCH * values_per_sample:
        forward = {
            "ok": True,
            "detail": (
                f"forward pass produced output shape {tuple(out.shape)}, "
                f"reshapeable to (batch, {shape_str})"
            ),
            "output_shape": list(out.shape),
        }
    else:
        forward = {
            "ok": False,
            "detail": (
                f"forward pass ran but output shape {tuple(out.shape)} is not "
                f"reshapeable to (batch={_FORWARD_BATCH}, {shape_str}): the "
                "eval companion does gen_designs.reshape(n_samples, "
                f"*design_shape), which needs exactly {values_per_sample} "
                "values per sample (an out_channels != 1 generator fails this)."
            ),
            "output_shape": list(out.shape),
        }
    return family, forward


def _run_local_dryrun(
    script_path: Path, problem_id: str, *, force_single_worker: bool = True
) -> dict[str, Any]:
    """Run the candidate as a 1-epoch subprocess against real engibench data.

    ``problem_id`` is passed through to the script as ``--problem-id``
    so the dryrun loads the actual problem the caller is validating
    against (instead of always beams2d, which would silently mismatch
    a heatconduction3d candidate's dataloader assumptions).

    ``force_single_worker`` (default True) appends ``--n-cpu 0`` so the
    candidate's ``DataLoader`` loads in the main process. This is a *macOS-dev*
    fix, not a coverage change: a candidate that (idiomatically, like engiopt)
    sets ``num_workers=args.n_cpu`` spawns worker processes, and on macOS
    (Python's default ``spawn`` start method) those workers crash with an opaque
    ``DataLoader worker (pid ...) exited unexpectedly`` *before* any of the
    candidate's own code runs -- masking real bugs and burning the agent's
    iteration budget on a non-bug it can't diagnose. The crash is a Mac-only
    artifact (the Linux GPU cluster uses ``fork`` and runs ``n_cpu`` workers
    fine), and it only bites the tiers that blank the dataloader (B2: t2, t5).
    ``num_workers=0`` loads the *same* data through the *same* pipeline, just
    in-process, so every failure mode this dryrun exists to catch (dataloader
    construction, collate, ``draw_batch``, logging) is still caught. Disabled
    for agent-declared (T6 v2) candidates, whose author-written Args are not
    guaranteed to expose ``--n-cpu`` (fill tiers keep the preserved B1 Args,
    which always define ``n_cpu``).

    The local analogue of ``dryrun_training_script`` -- same intent (catch the
    class of failures that only surface when the agent's dataloader / sampler /
    logging blocks actually touch the engibench dataset and run through one
    forward+backward+checkpoint cycle), but no SSH, no SLURM queue wait. This is
    what the static checks + the fixed-tensor forward pass above cannot reach:

      * Dataloader-construction bugs: ``DatasetDict["optimal_design"]``
        ``KeyError`` (forgot the ``["train"]`` split), missing
        ``with_format("torch")``, missing ``TensorDataset`` wrapping, missing
        ``flatten(1)`` on the design column, variable-length condition columns
        that ``default_collate`` can't stack.
      * ``draw_batch`` with the wrong signature (sampling the dataset instead
        of the generator).
      * Logging callbacks that reference symbols missing from the agent's
        scope.

    Mirrors the SLURM wrapper's invocation (``training_code_hpc._training_command``)
    -- ``--problem-id <problem_id> --track --save-model --seed 1`` -- so the same
    code paths execute that will run on the cluster. ``--save-model`` is
    especially important: it gates the B8 checkpoint + wandb artifact block,
    so without it the dryrun would silently skip the cross-file contract paths
    we otherwise only check statically. Adds fast-iteration overrides on top:
    ``--n-epochs 1 --batch-size 4 --sample-interval <_DRYRUN_SAMPLE_INTERVAL>``
    (the last triggers the B7 image-grid + B6's ``draw_batch`` on the very
    first batch, and only there).

    wandb runs in offline mode (no auth needed; ``log_artifact`` still queues
    to a local dir), and the script's outputs are scoped to a tempdir so the
    dryrun can't pollute the caller's cwd or leak wandb runs. That includes
    wandb's data dir: ``log_artifact`` copies each file into
    ``<data dir>/artifacts/staging``, and an offline run never uploads it, so
    with the default data dir every dryrun left its checkpoints there for good
    (22 GB of them on one Mac).
    """
    # Absolute path so the subprocess can find the script after we chdir into
    # the tempdir below.
    abs_script = str(script_path.resolve())
    with tempfile.TemporaryDirectory(prefix="engiai_local_dryrun_") as cwd:
        # WANDB_MODE / WANDB_SILENT / WANDB_DATA_DIR are forced -- they're
        # dryrun semantics: the subprocess must not require wandb auth or
        # pollute the user's wandb account or data dir, even if the user has
        # those vars set differently for their own work. The data dir is
        # where log_artifact stages its copies, so it goes inside the tempdir
        # and is deleted with it.
        env = {
            **os.environ,
            "WANDB_MODE": "offline",
            "WANDB_SILENT": "true",
            "WANDB_DATA_DIR": str(Path(cwd) / "wandb-data"),
        }
        # The reference NetG uses transforms.Resize (bilinear interpolation);
        # its backward isn't implemented on Apple MPS, so we want the CPU
        # fallback by default on macOS dev machines. setdefault preserves any
        # pre-existing user value (e.g. someone debugging torch with the flag
        # explicitly set to "0" to force the failure). No-op on Linux/CUDA
        # where MPS isn't probed.
        env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        try:
            dryrun_argv = [
                sys.executable,
                abs_script,
                # Mirror the SLURM wrapper's invocation (training_code_hpc.
                # _training_command) so the dryrun exercises the *same* code
                # paths the cluster run will. In particular --save-model
                # gates the B8 checkpoint + wandb artifact block; without it
                # the dryrun would silently skip the very block whose
                # cross-file contracts validate_training_script otherwise
                # only checks statically. NB: two *deliberate* departures from
                # that mirror follow -- the --n-epochs 1 / --batch-size 4 speed
                # overrides, and --n-cpu 0 (the macOS-spawn worker-crash guard
                # below). Both are intentional dryrun semantics, not drift to
                # "fix" back toward the cluster invocation.
                "--problem-id",
                problem_id,
                "--track",  # offline mode set via WANDB_MODE in env, no auth needed
                "--save-model",
                "--seed",
                "1",
                # Extra "fast" overrides on top of the SLURM-equivalent set:
                "--n-epochs",
                "1",
                "--batch-size",
                "4",
                # fire the B7 image-grid (which calls draw_batch -> B6) on
                # the very first batch only, so the sampler is exercised even
                # at n_epochs=1 without a grid per batch (see the constant).
                "--sample-interval",
                str(_DRYRUN_SAMPLE_INTERVAL),
            ]
            # Force single-process data loading so a candidate's idiomatic
            # num_workers=args.n_cpu doesn't crash the DataLoader worker under
            # macOS spawn (see docstring). Same pipeline, same coverage.
            if force_single_worker:
                dryrun_argv += ["--n-cpu", "0"]
            # Fail-fast guard for matrix isolation: when a per-cell wandb project is
            # set, the full run passes --wandb-project, so validate here (offline)
            # that the candidate accepts that flag rather than crashing at full-run
            # time. Matters mainly for T6 (agent authors Args); T2-T5 keep
            # wandb_project in preserved template code so they always accept it.
            _wandb_project = os.getenv("TRAINING_CODE_WANDB_PROJECT")
            if _wandb_project:
                dryrun_argv += ["--wandb-project", _wandb_project]
            result = subprocess.run(
                dryrun_argv,
                env=env,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=_LOCAL_DRYRUN_TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "detail": (
                    f"Local dryrun timed out after {_LOCAL_DRYRUN_TIMEOUT_S}s. "
                    "Either the script is stuck on dataset download / blocking I/O "
                    "or training is too slow on CPU; consider a smaller batch_size."
                ),
            }

        if result.returncode == 0:
            return {
                "ok": True,
                "detail": "Local 1-epoch run completed cleanly against real engibench data.",
            }

        # Surface the tail of stderr (where Python's default excepthook writes
        # tracebacks). Fall back to stdout if stderr is empty -- some scripts
        # or libs route errors to stdout (e.g. a caught exception that gets
        # `print`-reported and `sys.exit(1)`-ed). Without the fallback the
        # agent would see an empty tail and have to re-generate blind.
        stderr_text = result.stderr.strip()
        stdout_text = result.stdout.strip()
        tail_source = stderr_text or stdout_text
        tail_lines = tail_source.splitlines()[-30:]
        stream_label = "stderr" if stderr_text else "stdout (stderr was empty)"
        return {
            "ok": False,
            "detail": (
                f"Local 1-epoch run failed (exit {result.returncode}). "
                f"Last lines of {stream_label}:\n" + "\n".join(tail_lines)
            ),
        }


@tool
def write_training_script(
    code: str,
    filename: str = "cgan_cnn_2d_candidate.py",
    subdir: str | None = None,
) -> dict[str, Any]:
    """Persist a filled-in GAN training script to disk for the HPC training workflow.

    Use this after you have completed the blanked regions of the training file.
    Every call writes to a **unique, timestamped path** under
    ``outputs/training_scripts/`` -- no invocation overwrites a prior one, so
    every iteration of the agent's authoring is preserved on disk for
    audit / debugging (the same pattern stl_export uses for design outputs).
    The exact path is returned in ``script_path`` and is what the
    SLURM-submission tools (next workflow step) transfer to the cluster.
    Always call :func:`validate_training_script` on the returned path before
    submitting -- this tool only persists and syntax-checks.

    Because each filename is unique, the full timestamped stem flows through
    to ``generate_training_slurm`` as the algorithm name and into the wandb
    artifact (``{problem_id}_{algorithm}_generator``), so concurrent or
    successive iterations never collide on the cluster.

    Args:
        code: The complete training-script source (every blank filled in).
        filename: Base name to prefix the timestamped file with (default:
            ``cgan_cnn_2d_candidate.py``). Any directory part is ignored; the
            file always lands in ``outputs/training_scripts/[<subdir>/]``. A
            missing ``.py`` suffix is added. The actual saved name is
            ``<stem>_<YYYYMMDD_HHMMSS>_<ms>_<counter>.py``.
        subdir: Optional subdirectory under ``outputs/training_scripts/`` for
            grouping iterations. For the ``training_code_*`` benchmarks the
            agent should pass the prompt's ``prompt_style`` (e.g. ``t2-terse``,
            ``t3-verbose``) so iterations are organised by tier x verbosity in
            the audit trail. Must be a plain identifier (``[A-Za-z0-9_-]+``);
            anything with ``/``, ``..``, spaces, or other shell metacharacters
            is rejected.

    Returns:
        dict with:
        - success: bool (whether the file was written)
        - script_path: str (path to the versioned file, relative to the
          current working directory; pass this exact path to
          ``validate_training_script`` and ``generate_training_slurm``)
        - num_lines: int
        - num_chars: int
        - syntax_ok: bool (advisory; True iff the code compiles)
        - syntax_error: str | None (the syntax error if syntax_ok is False)
        - message: str
    """
    if not code.strip():
        return {
            "success": False,
            "error": "Refusing to write an empty training script.",
        }

    incomplete_reason = _looks_incomplete(code)
    if incomplete_reason:
        return {
            "success": False,
            "error": (
                f"This does not look like a complete training script: "
                f"{incomplete_reason}. write_training_script saves the file VERBATIM "
                "-- it has no diff/patch mode and does not expand placeholders or "
                "`...` stubs. Re-send the ENTIRE script: every line, all preserved "
                "code plus your filled-in blanks."
            ),
        }

    if subdir is not None and not _SAFE_SUBDIR_RE.match(subdir):
        return {
            "success": False,
            "error": (
                f"Unsafe subdir '{subdir}': must match [A-Za-z0-9_-]+ "
                "(no path separators, no '..', no spaces or shell metacharacters)."
            ),
        }

    name = Path(filename).name or "cgan_cnn_2d_candidate.py"
    stem = Path(name).stem  # strip a trailing .py if the caller included it
    # Guard the dotfile case: Path(".py").stem == ".py" (Python treats it as a
    # hidden file with no extension), which would produce a hidden output like
    # `.py_<timestamp>.py`. Anything starting with `.` or that's empty falls
    # back to the canonical stem.
    if not stem or stem.startswith("."):
        stem = "cgan_cnn_2d_candidate"

    try:
        path = _write_versioned_atomic(code, stem, subdir)
    except RuntimeError as exc:
        # Exhausted retries -- surface a structured failure rather than crash
        # the tool a scorer/agent is calling.
        return {"success": False, "error": str(exc)}

    syntax_ok, syntax_detail = _compile_check(code, path)
    num_lines = code.count("\n") + 1
    # Console marker so each (re)generation is visible in the run log -- e.g. when
    # the agent rewrites the candidate after a failed job (greppable tag).
    logger.info(
        "📝 NEW TRAINING SCRIPT written: %s (%d lines, syntax %s)",
        path,
        num_lines,
        "OK" if syntax_ok else f"ERROR: {syntax_detail}",
    )
    return {
        "success": True,
        "script_path": str(path),
        "num_lines": num_lines,
        "num_chars": len(code),
        "syntax_ok": syntax_ok,
        "syntax_error": None if syntax_ok else syntax_detail,
        "message": (
            f"Wrote training script to {path} ({num_lines} lines). "
            + (
                "Syntax OK -- now call validate_training_script before submitting."
                if syntax_ok
                else f"WARNING: syntax error -- {syntax_detail}"
            )
        ),
    }


@tool
def validate_training_script(  # noqa: PLR0912, PLR0915
    script_path: str,
    run_local_dryrun: bool = True,
    problem_id: str = "beams2d",
    algorithm_id: str | None = None,
    require_sample: bool = False,
) -> dict[str, Any]:
    """Validate an engiopt training script locally before submitting it to HPC.

    The gate to run before spending cluster time on a training job. Runs five
    checks in order and reports each independently:

      1. syntax        -- the file compiles.
      2. contracts     -- the four cross-file contracts the eval companion relies
                          on: the algorithm's primary class is importable, its
                          constructor takes the family's canonical kwargs, the
                          checkpoint is saved under the algorithm's primary
                          model_type key, and the wandb artifact name + seed
                          alias match the algorithm's convention.
      3. family        -- the candidate's primary model matches the algorithm's
                          architectural family (e.g. convolutional for
                          ``cgan_cnn_2d``, MLP for ``gan_2d``). Dispatched via
                          :func:`benchmarks.shared.family_handlers.get_handler`.
      4. forward_pass  -- the primary model actually runs a forward pass on the
                          problem's tensor shapes and returns an output the eval
                          companion can reshape (catches a model that constructs
                          but crashes or produces the wrong size at call time).
      4b. sample       -- (functional track only, when ``require_sample=True``)
                          the agent-authored top-level ``sample()`` returns
                          designs of shape ``(n, *design_shape)`` in ``[0, 1]``.
                          A few-millisecond CPU check; omitted entirely on the
                          canonical track.
      5. local_dryrun  -- runs the candidate as a subprocess (``--n-epochs 1
                          --batch-size 4``, wandb offline) against the real
                          engibench dataset. Catches the dataloader / sampler /
                          logging-block failures that *only* surface against
                          real data (``DatasetDict["optimal_design"]`` KeyError,
                          missing ``["train"]`` split, default_collate variable-
                          length errors, ``draw_batch`` wrong-signature, ...).
                          ~30-60s on a clean candidate; opt-out via
                          ``run_local_dryrun=False`` for fast iteration.

    The shape facts (``n_conds``, ``design_shape``) come from
    :data:`PROBLEM_MANIFEST[problem_id]`; the class name + checkpoint key +
    artifact convention come from :data:`ALGORITHM_MANIFEST[algorithm_id]`;
    the construction + forward + family-check rules come from the
    :class:`FamilyHandler` dispatched on the algorithm. ``problem_id`` defaults
    to ``beams2d``; ``algorithm_id`` defaults to the algorithm inferred from the
    candidate's filename stem (``cgan_cnn_2d`` for an unrecognized stem) -- pass
    it explicitly to override.

    Args:
        script_path: Path to a candidate training ``.py`` file (e.g. the
            ``script_path`` returned by :func:`write_training_script`).
        run_local_dryrun: If True (default), run the local 1-epoch dryrun.
            Skipped automatically when a cheaper check has already failed
            (no point spending a subprocess to reproduce a syntax error). Set
            False to skip it for fast iteration; production / pre-submit
            validation should leave it on.
        problem_id: Key into :data:`PROBLEM_MANIFEST` -- supplies ``n_conds``
            and ``design_shape``. Defaults to ``"beams2d"``.
        algorithm_id: Key into :data:`ALGORITHM_MANIFEST` -- supplies the
            class name, model_type, and family. Defaults to ``None``, which
            infers the algorithm from the candidate's filename stem (matching
            ``generate_training_slurm``); an unrecognized stem falls back to
            ``"cgan_cnn_2d"``. Pass explicitly to override.
        require_sample: If True, additionally run the functional-track ``sample``
            check -- the candidate must expose a top-level ``sample()`` returning
            designs of shape ``(n, *design_shape)`` in ``[0, 1]``. Default False
            (canonical track); set True for the ``*-func`` tiers where the agent
            authors the sampler.

    Returns:
        Always the same shape:
        - success: bool (True iff every check passed)
        - script_path: str
        - checks: dict mapping a check name to ``{"ok": bool, "detail": str, ...}``.
          A full run reports all eight (``syntax``, ``symbol``, ``signature``,
          ``checkpoint``, ``artifact_name``, ``family``, ``forward_pass``,
          ``local_dryrun``) -- plus ``sample`` when ``require_sample=True`` --
          but validation short-circuits on a precondition: a
          missing file reports only ``file_found``, a syntax error reports
          only ``syntax``, and an unknown ``problem_id`` / ``algorithm_id``
          reports only the matching lookup error. Iterate ``checks`` /
          ``failed`` rather than assuming a fixed key set.
        - failed: list[str] (names of the checks that did not pass)
        - message: str (an actionable summary)
    """
    path = Path(script_path)
    if not path.exists():
        return {
            "success": False,
            "script_path": str(path),
            "checks": {
                "file_found": {
                    "ok": False,
                    "detail": f"training script not found: {script_path}",
                }
            },
            "failed": ["file_found"],
            "message": f"Training script not found: {script_path}",
        }

    # Deferred, and deliberately below the existence check: these pull engibench
    # and torch (~2.5 s on a cold interpreter). An agent probing a wrong path is
    # a common first call, and that answer needs none of this. Keeping the
    # imports here also means a broken benchmarks/ install still returns a
    # useful "file not found" instead of an import error.
    from benchmarks.shared import contract_validator  # noqa: PLC0415
    from benchmarks.shared.agent_contract import AgentContractError  # noqa: PLC0415
    from benchmarks.shared.algorithm_contracts import (  # noqa: PLC0415
        ALGORITHM_MANIFEST,
        resolve_algorithm_contract,
    )
    from benchmarks.shared.problem_contracts import PROBLEM_MANIFEST  # noqa: PLC0415

    # Derive the algorithm from the candidate's filename stem when not given, so
    # validation matches generate_training_slurm's stem-based --algo derivation
    # (the agent names candidates ``<algo>_candidate.py``). This makes the stem
    # the single source of truth for the algorithm across write -> validate ->
    # submit -- otherwise a diffusion candidate validated without an explicit
    # algorithm_id would be checked against the cGAN contract. Falls back to the
    # cGAN default for an unrecognized stem, preserving historical behaviour.
    if algorithm_id is None:
        algorithm_id = canonical_algorithm(path.stem) or "cgan_cnn_2d"

    # Harness lever: bind validation + the local dry-run to the registered
    # benchmark's problem so a problem-agnostic prompt validates against the
    # right contract. Unset -> the tool/agent-supplied value (default beams2d).
    problem_id = harness_problem_id(problem_id)

    # Resolve the (problem, algorithm) pair before doing any work. A bad id
    # is reported as a single ``problem_lookup`` / ``algorithm_lookup`` check
    # rather than a confusing cascade of downstream failures.
    if problem_id not in PROBLEM_MANIFEST:
        available = ", ".join(sorted(PROBLEM_MANIFEST))
        return {
            "success": False,
            "script_path": str(path),
            "checks": {
                "problem_lookup": {
                    "ok": False,
                    "detail": (
                        f"unknown problem_id {problem_id!r}; available: {available}."
                    ),
                }
            },
            "failed": ["problem_lookup"],
            "message": f"Unknown problem_id {problem_id!r}.",
        }
    if algorithm_id not in ALGORITHM_MANIFEST:
        available = ", ".join(sorted(ALGORITHM_MANIFEST))
        return {
            "success": False,
            "script_path": str(path),
            "checks": {
                "algorithm_lookup": {
                    "ok": False,
                    "detail": (
                        f"unknown algorithm_id {algorithm_id!r}; available: {available}."
                    ),
                }
            },
            "failed": ["algorithm_lookup"],
            "message": f"Unknown algorithm_id {algorithm_id!r}.",
        }
    problem = PROBLEM_MANIFEST[problem_id]

    src = path.read_text()

    # 1. Syntax. A syntax error makes every later check fail with the same cause,
    # so report it alone -- a single, clear signal beats five identical ones.
    syntax_ok, syntax_detail = _compile_check(src, path)
    if not syntax_ok:
        syntax_only: dict[str, Any] = {"syntax": {"ok": False, "detail": syntax_detail}}
        return {
            "success": False,
            "script_path": str(path),
            "checks": syntax_only,
            "failed": ["syntax"],
            "message": f"Syntax error -- fix it before re-validating: {syntax_detail}",
        }

    # Resolve the contract from the candidate's SOURCE: a top-level CONTRACT (T6 v2)
    # drives its agent-declared interface; otherwise the registered contract for
    # algorithm_id. Resolved the SAME way the eval path does, so validate and eval
    # agree on the interface a candidate declares. A malformed CONTRACT is reported as
    # its own failing check rather than crashing the tool.
    try:
        resolved = resolve_algorithm_contract(src, algorithm=algorithm_id)
    except AgentContractError as e:
        return {
            "success": False,
            "script_path": str(path),
            "checks": {
                "contract_declaration": {
                    "ok": False,
                    "detail": f"malformed top-level CONTRACT: {e}",
                }
            },
            "failed": ["contract_declaration"],
            "message": f"Malformed CONTRACT declaration -- fix it before re-validating: {e}",
        }
    # algorithm_id was validated to be in ALGORITHM_MANIFEST above, so a non-agent
    # candidate always resolves to a registered contract (never None here).
    contract = resolved if resolved is not None else ALGORITHM_MANIFEST[algorithm_id]

    # A novel (agent-declared, T6 v2) family has NO static forward verification --
    # family + forward_pass are skipped below (no FamilyHandler), so the `sample` check
    # is its ONLY forward exercise. Require it regardless of the caller's flag, so a v2
    # candidate can never be reported valid (or earn code_quality) with an unchecked
    # forward.
    if contract.agent_declared:
        require_sample = True

    # 2. Cross-file contracts. validate_with_module imports the
    # candidate once and hands back the module so the family + forward checks
    # below reuse it instead of re-importing (and re-executing) the file. An
    # import failure is reported via the per-contract details + import_error,
    # and the returned module is None.
    report, mod = contract_validator.validate_with_module(
        path, contract=contract, problem=problem
    )
    import_error = report.extras.get("import_error")

    checks: dict[str, Any] = {
        "syntax": {"ok": True, "detail": syntax_detail},
        "symbol": {"ok": report.symbol.ok, "detail": report.symbol.detail},
        "signature": {"ok": report.signature.ok, "detail": report.signature.detail},
        "checkpoint": {"ok": report.checkpoint.ok, "detail": report.checkpoint.detail},
        "artifact_name": {
            "ok": report.artifact_name.ok,
            "detail": report.artifact_name.detail,
        },
    }

    # 3 + 4. Family + forward pass on the already-imported module. If the
    # contract pass hit an import error, mod is None and there's nothing to
    # run them against.
    if mod is None:
        blocked = {
            "ok": False,
            "detail": "skipped: candidate failed to import (see contract details)",
        }
        checks["family"] = dict(blocked)
        checks["forward_pass"] = dict(blocked)
    elif contract.agent_declared:
        # A novel (agent-declared, T6 v2) family has no FamilyHandler and no canonical
        # forward signature to check against; the `sample` check (required for these
        # tiers) exercises the agent's OWN forward path instead. Marked ok so the
        # non-applicable checks don't block an otherwise-valid candidate.
        skipped = {
            "ok": True,
            "detail": "skipped: agent-declared (novel) family -- exercised by the `sample` check",
        }
        checks["family"] = dict(skipped)
        checks["forward_pass"] = dict(skipped)
    else:
        try:
            family, forward = _check_family_and_forward(
                mod, contract=contract, problem=problem
            )
        except Exception as e:  # pragma: no cover - backstop: tool must return a dict
            # _check_family_and_forward runs arbitrary candidate code; an
            # unanticipated raise must still come back as a structured failing
            # check, not crash the tool a scorer/agent is calling.
            blocked = {"ok": False, "detail": f"{type(e).__name__}: {e}"}
            family, forward = dict(blocked), dict(blocked)
        checks["family"] = family
        checks["forward_pass"] = forward

    # 4b. (functional track only) the agent-authored sample() adapter produces
    # designs of the right shape/space. A few-millisecond CPU check, run before
    # the dryrun gate so a bad sampler short-circuits the subprocess. Gated on
    # require_sample so the canonical track's `checks` set is byte-identical.
    if require_sample:
        if mod is None:
            checks["sample"] = {
                "ok": False,
                "detail": "skipped: candidate failed to import (see contract details)",
            }
        else:
            try:
                sample_result = contract_validator.check_sample(
                    mod, problem=problem, contract=contract
                )
                checks["sample"] = {
                    "ok": sample_result.ok,
                    "detail": sample_result.detail,
                }
            except (
                Exception
            ) as e:  # pragma: no cover - backstop: tool must return a dict
                checks["sample"] = {"ok": False, "detail": f"{type(e).__name__}: {e}"}

    # 5. Local 1-epoch dryrun. The most expensive check, gated:
    #   * Skip on opt-out (caller wants fast iteration).
    #   * Skip when an earlier check already failed -- the subprocess would
    #     just reproduce the same error at much higher cost. Marked ok=True
    #     in that case so it doesn't double-count the prior failure in the
    #     `failed` list; the detail explains the skip.
    failed_so_far = [name for name, result in checks.items() if not result["ok"]]
    if not run_local_dryrun:
        checks["local_dryrun"] = {
            "ok": True,
            "detail": "skipped: run_local_dryrun=False (opt-out for fast iteration).",
        }
    elif failed_so_far:
        checks["local_dryrun"] = {
            "ok": True,
            "detail": (
                f"skipped: an earlier check already failed ({', '.join(failed_so_far)}); "
                "fix those before paying for a local dryrun subprocess."
            ),
        }
    else:
        checks["local_dryrun"] = _run_local_dryrun(
            path,
            problem_id=problem_id,
            # Fill tiers keep the preserved B1 Args (always define n_cpu), so
            # --n-cpu 0 is safe; agent-declared T6 v2 Args may not expose it.
            force_single_worker=not contract.agent_declared,
        )

    failed = [name for name, result in checks.items() if not result["ok"]]
    success = not failed
    if success:
        message = "All checks passed -- the script is ready to submit to HPC."
    else:
        message = "Validation failed: " + "; ".join(
            f"{name} ({checks[name]['detail']})" for name in failed
        )
    if import_error:
        message += f"\n\nImport traceback:\n{import_error}"

    return {
        "success": success,
        "script_path": str(path),
        "checks": checks,
        "failed": failed,
        "message": message,
    }
