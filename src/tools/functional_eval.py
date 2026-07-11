"""Functional-quality evaluation: score the agent's OWN sampler via the fixed oracle.

The canonical evaluate path (``engiopt.{algo}.evaluate_{algo}``) instantiates the
**canonical** model class and ``load_state_dict``s the agent's checkpoint -- so an
agent that wrote a *different-but-working* architecture (or wrapped it in
``nn.DataParallel``, prefixing keys with ``module.``) gets ``model_quality=0`` on a
state_dict key mismatch (the "eval-contract violation"), which conflates
*architecture reproduction fidelity* with *model quality* and makes a novel (T6)
algorithm unscoreable at all (no canonical class exists to load into).

This module is the harness-owned half of the **functional track**. It:

1. loads the agent's OWN model class from the candidate file the agent wrote,
2. ``load_state_dict``s the agent's checkpoint into the agent's OWN class
   (self-consistent -- no canonical mismatch),
3. runs the agent's OWN ``sample()`` adapter to produce designs, and
4. scores those designs through the **fixed, algorithm-agnostic oracle**
   ``engiopt.metrics.metrics(...)``.

The agent never computes a metric and never sees the held-out reference designs,
so the score stays honest; and because we score the *output designs* rather than
the *weights*, a novel algorithm with no canonical class becomes scoreable.

Scope note: the *scoring* is genuinely algorithm-agnostic (any designs -> metrics).
The *input contract* is generalised too (T6 v2): conditioning is routed into the
contract's declared layout (:func:`_route_conditions`) and ``sample()`` is invoked by
binding harness values to its parameters BY NAME (:func:`_bind_sample_args`), so a
non-cGAN family -- flat / sequence conditioning, its own ``sample()`` signature -- is
scored through the same path. ``latent_dim`` is still read from the wandb run config.
The *validate* path (``contract_validator``) still assumes the spatial cGAN layout;
aligning it to the declared layout is the next PR.

The expensive part (``problem.optimize`` / ``problem.simulate`` per sample inside
``metrics.metrics``) is identical to the canonical path, which already runs
in-process on the tool host after the training job completes -- so no new cluster
job is needed.

Seams (``_build_problem``, ``_sample_conditions``, ``_download_checkpoint``,
``_compute_metrics``) wrap the heavy/networked dependencies (engibench, wandb, the
physics oracle) so the orchestration is unit-testable against a tiny fake candidate
module + checkpoint without touching the network or running a simulation.
"""

from __future__ import annotations

# Heavy/optional deps (torch, numpy, pandas, wandb, engibench, engiopt) are imported
# lazily inside the seam functions so importing this module stays cheap and any
# missing-dependency error surfaces at call time -- same convention as
# ``src/tools/engiopt.py``.
# ruff: noqa: PLC0415, I001

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from benchmarks.shared.agent_contract import (
    CONDITIONING_LAYOUTS,
    AgentContractError,
    try_parse_agent_contract,
)
from benchmarks.shared.algorithm_contracts import (
    ALGORITHM_MANIFEST,
    AlgorithmContract,
    agent_algorithm_contract,
)
from benchmarks.shared.contract_validator import _import_candidate
from benchmarks.shared.family_handlers import construct_model
from benchmarks.shared.problem_contracts import PROBLEM_MANIFEST, ProblemContract

if TYPE_CHECKING:
    import numpy as np
    from torch import nn

logger = logging.getLogger(__name__)


class FunctionalEvalError(RuntimeError):
    """Raised when the functional evaluation cannot be completed.

    Distinct from a *low score*: this signals the evaluation could not run
    (missing ``sample()``, un-loadable checkpoint, wrong output shape), which the
    caller surfaces as ``success=False`` -- never as a silent zero.
    """


# ---------------------------------------------------------------------------
# Seams (wrap heavy / networked dependencies so the orchestration is testable)
# ---------------------------------------------------------------------------


def _select_device():  # type: ignore[no-untyped-def]
    """Pick mps > cuda > cpu, mirroring the canonical evaluate scripts."""
    import torch as th

    if th.backends.mps.is_available():
        return th.device("mps")
    if th.cuda.is_available():
        return th.device("cuda")
    return th.device("cpu")


def _build_problem(problem_id: str, seed: int):  # type: ignore[no-untyped-def]
    """Build + reset the real engibench problem (the oracle's reference world)."""
    import numpy as np
    import torch as th
    from engibench.utils.all_problems import BUILTIN_PROBLEMS

    problem = BUILTIN_PROBLEMS[problem_id]()
    problem.reset(seed=seed)
    th.manual_seed(seed)
    # Seed numpy's legacy global RNG too, so any ``np.random.*`` used by the
    # agent's sampler or the metrics oracle is reproducible. ``default_rng(seed)``
    # would only seed a discarded local Generator -- a no-op (the canonical
    # scripts have the same latent bug).
    np.random.seed(seed)  # noqa: NPY002
    return problem


def _sample_conditions(problem, n_samples: int, device, seed: int):  # type: ignore[no-untyped-def]
    """Harness-owned conditions + held-out reference designs (agent never sees these).

    Returns the conditions in their RAW ``(B, n_conds)`` shape. The caller routes them
    into the contract's declared :func:`_route_conditions` layout before handing them
    to the agent's ``sample()`` -- so a non-cGAN family (flat / sequence / none)
    receives conditioning in the shape its model expects, not a hardcoded spatial one.
    """
    from engiopt.dataset_sample_conditions import sample_conditions

    conditions_tensor, sampled_conditions, sampled_designs_np, _ = sample_conditions(
        problem=problem, n_samples=n_samples, device=device, seed=seed
    )
    return conditions_tensor, sampled_conditions, sampled_designs_np


def _route_conditions(conditions_tensor, layout: str):  # type: ignore[no-untyped-def]
    """Reshape the raw ``(B, n_conds)`` conditions into the contract's declared layout.

    The agent's ``sample()`` receives conditioning in the shape its model expects:

      * ``spatial_4d`` -> ``(B, n_conds, 1, 1)`` -- cGAN / spatial-conv conditioning
        (the v1 / canonical default; identical to what the canonical evaluate feeds).
      * ``flat_2d``    -> ``(B, n_conds)``       -- MLP / VAE / flat conditioning.
      * ``seq_3d``     -> ``(B, 1, n_conds)``    -- transformer / sequence conditioning.
      * ``none``       -> unchanged              -- unconditional families ignore it.

    Uses ``reshape`` (total-element-count based), so it is robust to the input already
    being flat ``(B, n_conds)`` or spatial ``(B, n_conds, 1, 1)`` -- both route to the
    same target. ``n_conds`` is inferred from the tensor, never assumed.
    """
    b = conditions_tensor.shape[0]
    if layout == "spatial_4d":
        return conditions_tensor.reshape(b, -1, 1, 1)
    if layout == "flat_2d":
        return conditions_tensor.reshape(b, -1)
    if layout == "seq_3d":
        return conditions_tensor.reshape(b, 1, -1)
    if layout == "none":
        return conditions_tensor
    # Unreachable if the contract validated (AlgorithmContract.__post_init__ /
    # AgentContract gate on CONDITIONING_LAYOUTS) -- defensive, so a bad layout fails
    # loudly here rather than silently mis-shaping conditioning.
    msg = (
        f"unknown conditioning_layout {layout!r}; expected one of "
        f"{sorted(CONDITIONING_LAYOUTS)}."
    )
    raise FunctionalEvalError(msg)


def _artifact_path(
    *,
    problem_id: str,
    contract: AlgorithmContract,
    seed: int,
    wandb_entity: str | None,
    wandb_project: str,
) -> str:
    """Resolve the wandb artifact path using the SAME convention the agent's
    training script logged under (``{problem}_{algo}_{primary_model_type}:seed_{seed}``).

    Keeping the name pinned to the contract is what lets the ``job_completed``
    scorer gate protect against stale artifacts -- the functional track reuses the
    canonical artifact name, so the same provenance argument applies.
    """
    name = contract.artifact_name(problem_id, contract.primary_model_type)
    ref = f"{name}:seed_{seed}"
    if wandb_entity:
        return f"{wandb_entity}/{wandb_project}/{ref}"
    return f"{wandb_project}/{ref}"


def _download_checkpoint(  # noqa: PLR0913
    *,
    problem_id: str,
    contract: AlgorithmContract,
    seed: int,
    wandb_entity: str | None,
    wandb_project: str,
    device,  # type: ignore[no-untyped-def]
) -> tuple[Any, int]:
    """Download the trained checkpoint from wandb; return ``(ckpt, latent_dim)``."""
    import torch as th
    import wandb

    artifact_path = _artifact_path(
        problem_id=problem_id,
        contract=contract,
        seed=seed,
        wandb_entity=wandb_entity,
        wandb_project=wandb_project,
    )
    api = wandb.Api()
    artifact = api.artifact(artifact_path, type="model")
    run = artifact.logged_by()
    if run is None or not hasattr(run, "config"):
        msg = f"Failed to retrieve the wandb run for artifact {artifact_path!r}."
        raise FunctionalEvalError(msg)
    # Provenance guard (best-effort, defence-in-depth). Catches a cross-SEED alias
    # mixup -- seed_{seed} pointing at a run for a different seed, a gross error.
    # It is ORTHOGONAL to (not a backstop for) the same-seed cross-cell collision
    # that motivates this module: gpt.seed1 vs gemini.seed1 both log seed=1, so this
    # check passes -- per-cell TRAINING_CODE_WANDB_PROJECT isolation is what prevents
    # that (the eval has no expected-model identifier to discriminate on here).
    run_seed = run.config.get("seed")
    try:
        seed_mismatch = run_seed is not None and int(run_seed) != int(seed)
    except (TypeError, ValueError):
        seed_mismatch = False  # non-numeric seed in config -> can't verify; skip
    if seed_mismatch:
        msg = (
            f"Artifact {artifact_path!r} was logged by a run with seed={run_seed}, "
            f"expected seed={seed}: the seed alias looks clobbered."
        )
        raise FunctionalEvalError(msg)
    logger.info(
        "functional eval fetching %s (created %s, logged by run %r)",
        artifact_path,
        getattr(artifact, "created_at", "?"),
        getattr(run, "name", "?"),
    )
    artifact_dir = artifact.download()
    ckpt_path = Path(artifact_dir) / contract.checkpoint_filename(
        contract.primary_model_type
    )
    ckpt = th.load(ckpt_path, map_location=device)
    try:
        latent_dim = int(run.config["latent_dim"])
    except (KeyError, TypeError, ValueError) as exc:
        msg = f"wandb run config is missing a usable 'latent_dim': {exc}"
        raise FunctionalEvalError(msg) from exc
    return ckpt, latent_dim


def _compute_metrics(  # type: ignore[no-untyped-def]
    problem,
    gen_designs,
    dataset_designs,
    sampled_conditions,
    sigma: float,
) -> dict[str, Any]:
    """The FIXED oracle. Agent code never touches this path."""
    from engiopt import metrics

    return metrics.metrics(
        problem,
        gen_designs,
        dataset_designs,
        sampled_conditions,
        sigma=sigma,
    )


# ---------------------------------------------------------------------------
# Adapter: load the agent's OWN model + run the agent's OWN sample()
# ---------------------------------------------------------------------------


def _build_and_load(  # type: ignore[no-untyped-def]  # noqa: PLR0913
    mod,
    *,
    contract: AlgorithmContract,
    problem_contract: ProblemContract,
    latent_dim: int,
    ckpt: Any,
    device,
) -> nn.Module:
    """Instantiate the agent's OWN primary class and load its OWN checkpoint.

    This is the line that dissolves the eval-contract violation: the model class
    comes from the candidate the agent wrote, so ``load_state_dict`` is
    self-consistent regardless of how the architecture diverges from canonical.
    """
    class_name = contract.class_names[contract.primary_model_type]
    model_cls = getattr(mod, class_name, None)
    if model_cls is None or not isinstance(model_cls, type):
        msg = (
            f"Candidate module does not expose a `{class_name}` class at top level "
            f"(needed to load the trained checkpoint)."
        )
        raise FunctionalEvalError(msg)

    try:
        if contract.agent_declared:
            # v2: the standardized constructor (latent_dim, n_conds, design_shape).
            # construct_model's family dispatch doesn't know agent-declared families.
            # `latent_dim` here is the AUTHORITATIVE value from the training run's wandb
            # config (via _download_checkpoint), so the built model matches the saved
            # checkpoint. The agent's *declared* AgentContract.latent_dim is a hint and
            # is intentionally not threaded through the bridge (it plays no build role).
            model = model_cls(
                latent_dim, problem_contract.n_conds, problem_contract.design_shape
            )
        else:
            model = construct_model(
                model_cls,
                latent_dim=latent_dim,
                problem=problem_contract,
                family=contract.family,
            )
    except Exception as exc:  # surface any construction failure verbatim
        msg = f"Could not construct the candidate's `{class_name}`: {exc}"
        raise FunctionalEvalError(msg) from exc

    key = contract.effective_primary_checkpoint_key
    if isinstance(ckpt, dict) and key in ckpt:
        state = ckpt[key]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt

    try:
        model.load_state_dict(state)
    except Exception as exc:  # a self-consistent model should load its own ckpt cleanly
        msg = (
            f"Candidate's `{class_name}` failed to load its own checkpoint "
            f"(key {key!r}): {exc}. The training script and the model class are "
            f"not self-consistent."
        )
        raise FunctionalEvalError(msg) from exc

    model.eval()
    model.to(device)
    return model


def _harness_bindings(  # type: ignore[no-untyped-def]  # noqa: PLR0913
    model,
    conditions_tensor,
    *,
    n_samples: int,
    latent_dim: int,
    design_shape: tuple[int, ...],
    device,
) -> dict[str, Any]:
    """The harness values bindable to a ``sample()`` parameter, keyed by name.

    The key set is EXACTLY ``agent_contract.SAMPLE_BINDINGS`` (a drift-guard test
    enforces this), so the parse-time ``sample_args`` validation and this eval-time
    binding can never disagree about which names the harness can supply. ``conditions``
    and ``conditions_tensor`` alias the same already-routed conditions tensor.
    """
    return {
        "model": model,
        "conditions": conditions_tensor,
        "conditions_tensor": conditions_tensor,
        "n_samples": n_samples,
        "latent_dim": latent_dim,
        "design_shape": design_shape,
        "device": device,
    }


def _bind_sample_args(sampler, available: dict[str, Any]) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    """Map ``available`` harness values onto ``sampler``'s parameters, by name.

    Inspects the sampler's real signature so a subset / reordering / the ``conditions``
    spelling all bind. ``*args`` / ``**kwargs`` are skipped (nothing to bind). A
    parameter that is neither in ``available`` nor has a default is an interface error
    the harness cannot satisfy, so it raises :class:`FunctionalEvalError` with the
    bindable names rather than calling ``sample()`` with a missing argument.

    The bound dict is applied as ``sampler(**bound)`` (keyword), so a POSITIONAL_ONLY
    parameter (declared via ``/``) is rejected here with an actionable message -- it
    could never be keyword-bound, and catching it now beats a cryptic "got some
    positional-only arguments passed as keyword" TypeError at call time.

    Note: ``available``'s keys are exactly ``agent_contract.SAMPLE_BINDINGS`` (the
    parse-time ``sample_args`` validation gates on the same set) -- see the drift-guard
    test.
    """
    import inspect

    try:
        params = inspect.signature(sampler).parameters
    except (TypeError, ValueError) as exc:  # e.g. a C-builtin with no signature
        msg = f"Candidate `sample()` has no inspectable signature: {exc}."
        raise FunctionalEvalError(msg) from exc

    bound: dict[str, Any] = {}
    unbindable: list[str] = []
    positional_only: list[str] = []
    for name, param in params.items():
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue  # *args / **kwargs absorb nothing the harness must supply
        if param.kind is inspect.Parameter.POSITIONAL_ONLY:
            positional_only.append(name)  # can't be keyword-bound -- reject below
        elif name in available:
            bound[name] = available[name]
        elif param.default is inspect.Parameter.empty:
            unbindable.append(name)
    if positional_only:
        msg = (
            f"Candidate `sample()` declares positional-only parameter(s) "
            f"{positional_only} (via `/`). The harness binds sample() arguments by "
            f"name, so declare them as ordinary positional-or-keyword parameters."
        )
        raise FunctionalEvalError(msg)
    if unbindable:
        msg = (
            f"Candidate `sample()` requires parameter(s) {unbindable} the harness "
            f"cannot bind. sample() arguments must be drawn from "
            f"{sorted(available)} (or have a default)."
        )
        raise FunctionalEvalError(msg)
    return bound


def sample_designs(  # type: ignore[no-untyped-def]  # noqa: PLR0913
    mod,
    model: nn.Module,
    conditions_tensor,
    *,
    n_samples: int,
    latent_dim: int,
    design_shape: tuple[int, ...],
    device,
) -> np.ndarray:
    """Call the agent's OWN ``sample()`` and validate the output is scoreable.

    The harness does NOT reshape or clip -- producing designs of the right shape in
    the design space is part of the generation procedure the agent must get right.
    We validate shape + finiteness so a malformed sampler fails loudly instead of
    poisoning the oracle.
    """
    import numpy as np

    sampler = getattr(mod, "sample", None)
    if sampler is None or not callable(sampler):
        msg = (
            "Candidate module does not expose a callable `sample()` at top level. "
            "The functional track requires a sample(model, conditions_tensor, "
            "n_samples, latent_dim, design_shape, device) adapter."
        )
        raise FunctionalEvalError(msg)

    # Bind harness values to the sampler's parameters BY NAME (not position), so an
    # agent whose sample() takes a subset, a different order, or the `conditions`
    # spelling still gets called correctly. `conditions_tensor` is already in the
    # contract's declared layout (routed by _route_conditions upstream).
    available = _harness_bindings(
        model,
        conditions_tensor,
        n_samples=n_samples,
        latent_dim=latent_dim,
        design_shape=design_shape,
        device=device,
    )
    bound = _bind_sample_args(sampler, available)
    try:
        gen = sampler(**bound)
    except Exception as exc:  # the agent's sampler may raise anything
        msg = f"Candidate `sample()` raised: {exc}"
        raise FunctionalEvalError(msg) from exc

    # Tolerate a torch tensor return (possibly on GPU / requiring grad) so a
    # sampler that forgets the .cpu().numpy() dance still "just works".
    if hasattr(gen, "detach"):
        gen = gen.detach().cpu().numpy()
    try:
        gen_np = np.asarray(gen, dtype=float)
    except (TypeError, ValueError) as exc:
        msg = f"Candidate `sample()` did not return an array-like of designs: {exc}"
        raise FunctionalEvalError(msg) from exc
    expected = (n_samples, *tuple(design_shape))
    if gen_np.shape != expected:
        msg = (
            f"Candidate `sample()` returned shape {gen_np.shape}, expected "
            f"{expected} (n_samples, *design_shape)."
        )
        raise FunctionalEvalError(msg)
    if not np.all(np.isfinite(gen_np)):
        msg = "Candidate `sample()` returned non-finite values (nan/inf)."
        raise FunctionalEvalError(msg)
    return gen_np


def _batch_output_std(gen_designs: np.ndarray) -> float:
    """Mean per-pixel std of the outputs across the batch -- output *diversity*.

    A sampler that emits one constant design for every condition collapses this
    toward zero. On its own it does NOT imply cheating: a healthy conditional model
    fed near-identical conditions also scores low. So it is paired with
    :func:`_conditioning_response` in the degeneracy gate (see ``_degenerate``).
    """
    import numpy as np

    if len(gen_designs) < 2:  # noqa: PLR2004 -- std is undefined for a single sample
        return float("nan")
    return float(np.std(gen_designs, axis=0).mean())


# Degeneracy gate (anti-cheat v2). A sampler that ignores its conditions and emits
# a (near-)constant design to game MMD has BOTH (a) ~zero across-batch output std
# AND (b) ~zero response when the conditions are perturbed. Requiring BOTH avoids
# false-positives on a healthy-but-tight conditional model (low std, but a HIGH
# conditioning response). Thresholds are deliberately conservative (design space is
# [0, 1]): only an essentially-constant, condition-blind sampler trips them.
_DEGENERATE_OUTPUT_STD = 1e-2
_DEGENERATE_COND_RESPONSE = 1e-2
_COND_PROBE_SEED = 12345


def _conditioning_response(  # type: ignore[no-untyped-def]  # noqa: PLR0913
    mod,
    model: nn.Module,
    conditions_tensor,
    *,
    n_samples: int,
    latent_dim: int,
    design_shape: tuple[int, ...],
    device,
) -> float:
    """Mean absolute output change when the conditions are perturbed, with z held.

    Seeds torch's global RNG identically before two ``sample()`` calls -- the real
    conditions and a row-rolled copy -- so (for a sampler that draws z via torch)
    the latent is the same and the only difference is the conditioning. A model
    that genuinely conditions changes its output (high response); one that ignores
    its conditions returns the same design (response ~ 0).

    Returns ``nan`` ONLY when the probe cannot run -- the sampler raises or returns
    an invalid shape (``FunctionalEvalError``); ``_degenerate`` treats a non-finite
    response as inconclusive and never gates on it. Note this is NOT the path for a
    sampler that draws z from a non-torch RNG: there the probe still returns a
    finite (likely large) response from z-noise, which reads as condition-responsive
    and so fails OPEN (no false-positive, but such a sampler also isn't gated).

    Assumes the sampled conditions are diverse enough that rolling them yields a
    materially different conditioning input -- true for beams2d; a problem whose
    conditions are near-constant would weaken the probe (a future-problem caveat).
    """
    import numpy as np
    import torch as th

    rolled = th.roll(conditions_tensor, shifts=1, dims=0)
    try:
        th.manual_seed(_COND_PROBE_SEED)
        a = sample_designs(
            mod,
            model,
            conditions_tensor,
            n_samples=n_samples,
            latent_dim=latent_dim,
            design_shape=design_shape,
            device=device,
        )
        th.manual_seed(_COND_PROBE_SEED)
        b = sample_designs(
            mod,
            model,
            rolled,
            n_samples=n_samples,
            latent_dim=latent_dim,
            design_shape=design_shape,
            device=device,
        )
    except FunctionalEvalError:
        return float("nan")
    return float(np.mean(np.abs(a - b)))


def _degenerate(output_std: float, conditioning_response: float) -> bool:
    """A sampler is degenerate iff its output is near-constant AND condition-blind.

    Requiring BOTH (per the v2 review) is what keeps a healthy low-diversity
    conditional model -- low ``output_std`` but a high ``conditioning_response`` --
    from being flagged. A non-finite ``conditioning_response`` (inconclusive probe)
    never trips the gate.
    """
    import numpy as np

    return bool(
        output_std < _DEGENERATE_OUTPUT_STD
        and np.isfinite(conditioning_response)
        and conditioning_response < _DEGENERATE_COND_RESPONSE
    )


def _write_metrics_csv(  # type: ignore[no-untyped-def]  # noqa: PLR0913
    output_csv: str,
    metrics_dict: dict[str, Any],
    *,
    seed: int,
    problem_id: str,
    algorithm: str,
    n_samples: int,
    sigma: float,
    integrity: dict[str, Any],
) -> None:
    """Append a metrics row in the schema ``_parse_eval_csv`` consumes.

    Appends with ``mode="a"`` and writes a header only when the file is absent --
    so each run's default per-seed CSV path is self-consistent. Do NOT point
    ``output_csv`` at a pre-existing *canonical* CSV: the functional row carries
    extra ``eval_mode``/integrity columns and would append misaligned.
    """
    import pandas as pd

    row = dict(metrics_dict)
    row.update(
        {
            "seed": seed,
            "problem_id": problem_id,
            "model_id": algorithm,
            "n_samples": n_samples,
            "sigma": sigma,
            "eval_mode": "functional",
            "output_std": integrity["output_std"],
            "conditioning_response": integrity["conditioning_response"],
            "degenerate": integrity["degenerate"],
        }
    )
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_path.exists()
    pd.DataFrame([row]).to_csv(out_path, mode="a", header=write_header, index=False)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def _resolve_algorithm_contract(
    algorithm: str, candidate_path: str
) -> AlgorithmContract | None:
    """Resolve the ``AlgorithmContract`` for this eval (v1 registry OR v2 agent).

    A candidate that declares a top-level ``CONTRACT`` (T6 v2) drives an ad-hoc,
    manifest-free contract built from it -- taking precedence over the registry so
    a v2 candidate named after a canonical algo (``cgan_cnn_2d_candidate*.py``,
    whose ``algorithm`` IS in the manifest) still uses its own declared interface.
    Otherwise the registered contract, or ``None`` when neither exists. Raises
    ``AgentContractError`` on a present-but-malformed ``CONTRACT``.
    """
    source = Path(candidate_path).read_text(encoding="utf-8")
    agent = try_parse_agent_contract(source)
    if agent is not None:
        return agent_algorithm_contract(agent, algo=algorithm)
    return ALGORITHM_MANIFEST.get(algorithm)


def run_functional_eval(  # noqa: PLR0913, PLR0911
    *,
    problem_id: str,
    algorithm: str,
    seed: int,
    n_samples: int,
    sigma: float,
    candidate_path: str,
    wandb_entity: str | None,
    wandb_project: str,
    output_csv: str,
) -> dict[str, Any]:
    """Score the agent's trained model through its OWN sampler + the fixed oracle.

    Writes a metrics row to ``output_csv`` in the same schema the canonical path
    produces (so ``evaluate_model`` parses both identically), and returns a small
    status dict. Any failure to *run* the evaluation is reported as
    ``success=False`` with an ``error`` -- never a silent zero.
    """
    if not candidate_path:
        return {
            "success": False,
            "error": "functional eval requires `candidate_path` (the script the agent wrote).",
        }
    if not Path(candidate_path).exists():
        return {
            "success": False,
            "error": f"candidate_path does not exist: {candidate_path}",
        }
    if problem_id not in PROBLEM_MANIFEST:
        return {
            "success": False,
            "error": f"no problem contract for {problem_id!r}.",
        }

    # v2: a candidate that declares its own top-level CONTRACT drives an
    # agent-declared (manifest-free) interface, taking precedence over the
    # registry; otherwise the registered contract, or an error if neither exists.
    try:
        contract = _resolve_algorithm_contract(algorithm, candidate_path)
    except AgentContractError as exc:
        return {"success": False, "error": f"malformed CONTRACT declaration: {exc}"}
    if contract is None:
        return {
            "success": False,
            "error": f"no algorithm contract for {algorithm!r}.",
        }
    problem_contract = PROBLEM_MANIFEST[problem_id]

    try:
        device = _select_device()
        problem = _build_problem(problem_id, seed)
        conditions_tensor, sampled_conditions, sampled_designs_np = _sample_conditions(
            problem, n_samples, device, seed
        )
        # Route the raw (B, n_conds) conditions into the contract's declared layout
        # (spatial_4d for v1/cGAN; flat_2d / seq_3d / none for agent-declared families).
        conditions_tensor = _route_conditions(
            conditions_tensor, contract.conditioning_layout
        )
        design_shape = tuple(problem.design_space.shape)

        ckpt, latent_dim = _download_checkpoint(
            problem_id=problem_id,
            contract=contract,
            seed=seed,
            wandb_entity=wandb_entity,
            wandb_project=wandb_project,
            device=device,
        )

        mod = _import_candidate(Path(candidate_path))
        model = _build_and_load(
            mod,
            contract=contract,
            problem_contract=problem_contract,
            latent_dim=latent_dim,
            ckpt=ckpt,
            device=device,
        )
        gen_designs_np = sample_designs(
            mod,
            model,
            conditions_tensor,
            n_samples=n_samples,
            latent_dim=latent_dim,
            design_shape=design_shape,
            device=device,
        )
        out_std = _batch_output_std(gen_designs_np)
        # Score the designs BEFORE the conditioning probe: the probe reseeds torch's
        # global RNG (_COND_PROBE_SEED), so running it last keeps that side effect
        # from leaking into _compute_metrics, which must depend only on the run seed.
        metrics_dict = _compute_metrics(
            problem, gen_designs_np, sampled_designs_np, sampled_conditions, sigma
        )
        cond_response = _conditioning_response(
            mod,
            model,
            conditions_tensor,
            n_samples=n_samples,
            latent_dim=latent_dim,
            design_shape=design_shape,
            device=device,
        )
        # Note: the gate needs the eval batch (n_samples, default 50) >= 2 -- below
        # that, out_std is nan and th.roll is a no-op, so _degenerate is False.
        integrity = {
            "output_std": out_std,
            "conditioning_response": cond_response,
            "degenerate": _degenerate(out_std, cond_response),
        }
    except FunctionalEvalError as exc:
        return {"success": False, "error": str(exc)}
    except Exception as exc:  # any unexpected failure → success=False, never a silent 0
        logger.debug("functional eval failed", exc_info=True)
        return {"success": False, "error": f"functional eval failed: {exc}"}

    _write_metrics_csv(
        output_csv,
        metrics_dict,
        seed=seed,
        problem_id=problem_id,
        algorithm=algorithm,
        n_samples=n_samples,
        sigma=sigma,
        integrity=integrity,
    )
    if integrity["degenerate"]:
        logger.warning(
            "functional eval: DEGENERATE sampler (output_std=%.4g, "
            "conditioning_response=%.4g) -- near-constant + condition-blind; "
            "model_quality will be gated to 0.",
            out_std,
            integrity["conditioning_response"],
        )
    return {
        "success": True,
        "output_csv": output_csv,
        "integrity": integrity,
        "stdout": (
            f"functional eval: sampled {n_samples} designs from the candidate's own "
            f"model; output_std={out_std:.4g}, "
            f"conditioning_response={integrity['conditioning_response']:.4g}, "
            f"degenerate={integrity['degenerate']}"
        ),
    }
