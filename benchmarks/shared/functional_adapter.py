"""Runtime adapter between the harness and an agent's declared model interface.

The functional / T6 tracks let an agent declare its OWN model interface (family,
conditioning layout, ``sample()`` signature) via a top-level ``CONTRACT`` -- see
:mod:`benchmarks.shared.agent_contract` for the static schema + parser. This module
is the RUNTIME half: given a resolved :class:`~benchmarks.shared.algorithm_contracts.AlgorithmContract`,
it

  * routes the raw ``(B, n_conds)`` conditions into the contract's declared layout
    (:func:`route_conditions`),
  * binds harness values onto the agent's ``sample()`` parameters BY NAME
    (:func:`bind_sample_args` + :func:`harness_bindings`), and
  * builds the agent's model, dispatching between the standardized agent constructor
    and the family-aware ``construct_model`` (:func:`build_model_from_contract`).

Both the eval path (:mod:`src.tools.functional_eval`) and the validate path
(:mod:`benchmarks.shared.contract_validator`) import these, so a candidate that passes
validate is exercised through the IDENTICAL interface it will be scored through.

Kept in ``benchmarks/shared`` (torch-free at import; the one heavy dependency,
``construct_model``, is imported lazily) so the src-side eval and the benchmarks-side
validate can both import it without a ``benchmarks -> src`` dependency.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any

from benchmarks.shared.agent_contract import CONDITIONING_LAYOUTS

if TYPE_CHECKING:
    from benchmarks.shared.algorithm_contracts import AlgorithmContract
    from benchmarks.shared.problem_contracts import ProblemContract


class AgentInterfaceError(RuntimeError):
    """The harness cannot route conditions to / bind arguments for the agent's
    declared ``sample()`` interface.

    Callers translate this into their own failure reporting -- a
    ``FunctionalEvalError`` on the eval path, a failing ``ContractResult`` on the
    validate path -- so a broken interface surfaces as a clean, actionable message
    rather than a cryptic ``TypeError`` deep in the agent's code.
    """


def route_conditions(conditions_tensor, layout: str):  # type: ignore[no-untyped-def]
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
    raise AgentInterfaceError(msg)


def harness_bindings(  # type: ignore[no-untyped-def]  # noqa: PLR0913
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


def bind_sample_args(sampler, available: dict[str, Any]) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    """Map ``available`` harness values onto ``sampler``'s parameters, by name.

    Inspects the sampler's real signature so a subset / reordering / the ``conditions``
    spelling all bind. ``*args`` / ``**kwargs`` are skipped (nothing to bind). A
    parameter that is neither in ``available`` nor has a default is an interface error
    the harness cannot satisfy, so it raises :class:`AgentInterfaceError` with the
    bindable names rather than calling ``sample()`` with a missing argument.

    The bound dict is applied as ``sampler(**bound)`` (keyword), so a POSITIONAL_ONLY
    parameter (declared via ``/``) is rejected here with an actionable message -- it
    could never be keyword-bound, and catching it now beats a cryptic "got some
    positional-only arguments passed as keyword" TypeError at call time.

    Note: ``available``'s keys are exactly ``agent_contract.SAMPLE_BINDINGS`` (the
    parse-time ``sample_args`` validation gates on the same set) -- see the drift-guard
    test.
    """
    try:
        params = inspect.signature(sampler).parameters
    except (TypeError, ValueError) as exc:  # e.g. a C-builtin with no signature
        msg = f"Candidate `sample()` has no inspectable signature: {exc}."
        raise AgentInterfaceError(msg) from exc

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
        raise AgentInterfaceError(msg)
    if unbindable:
        msg = (
            f"Candidate `sample()` requires parameter(s) {unbindable} the harness "
            f"cannot bind. sample() arguments must be drawn from "
            f"{sorted(available)} (or have a default)."
        )
        raise AgentInterfaceError(msg)
    return bound


def build_model_from_contract(  # type: ignore[no-untyped-def]
    model_cls,
    *,
    latent_dim: int,
    problem: ProblemContract,
    contract: AlgorithmContract,
):
    """Instantiate ``model_cls`` per the resolved contract.

    * agent-declared contract -> the standardized positional constructor
      ``(latent_dim, n_conds, design_shape)``; ``construct_model``'s family dispatch
      doesn't know agent-declared families.
    * registered / v1 contract -> the family-aware ``construct_model`` (which knows
      each engiopt family's canonical kwargs).

    ``latent_dim`` is supplied by the caller (the training run's wandb config on the
    eval path, a probe constant on the validate path). Any construction failure
    propagates verbatim -- each caller wraps it in its own failure reporting.
    """
    if contract.agent_declared:
        return model_cls(latent_dim, problem.n_conds, problem.design_shape)
    # Lazy: family_handlers pulls in torch; keep this module torch-free at import.
    from benchmarks.shared.family_handlers import construct_model  # noqa: PLC0415

    return construct_model(
        model_cls, latent_dim=latent_dim, problem=problem, family=contract.family
    )
