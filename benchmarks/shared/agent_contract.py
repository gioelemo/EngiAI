"""Agent-declared interface contract for the T6 v2 open-synthesis tier.

T6 v1 forces the agent's novel algorithm into the canonical cgan I/O shape (a
top-level ``Generator`` + a fixed ``sample()`` signature + the ``(B, n_conds, 1, 1)``
conditioning layout + the ``{problem}_{algo}_generator`` artifact). T6 v2 lets the
agent DECLARE its own interface -- any family, its own model class, conditioning
layout, checkpoint/artifact convention, and ``sample()`` argument names -- via a
top-level ``CONTRACT = {...}`` literal in its candidate script. The eval then
builds / loads / samples / scores from that declaration instead of the hardcoded
cgan contract.

This module owns the schema (:class:`AgentContract`) and a STATIC parser
(:func:`parse_agent_contract`) that reads the declaration via ``ast`` -- it never
imports or executes the candidate. Downstream (T6 v2 PR2+) turns an
``AgentContract`` into the runtime plumbing (manifest-free load, conditioning
router, sample-arg binding).

The reference-free scoring (MMD of the agent's designs vs held-out real designs)
is already algorithm-agnostic, so nothing here touches scoring -- only the I/O
interface is generalised.
"""

from __future__ import annotations

import ast
import dataclasses

# Conditioning layouts the eval knows how to route a raw ``(B, n_conds)``
# conditions tensor into before handing it to the agent's model. Kept as the
# single source of truth; the eval-side ConditioningFormatter (a later PR) must
# implement exactly these keys.
#   spatial_4d -> (B, n_conds, 1, 1)   (cgan / spatial conv conditioning)
#   flat_2d    -> (B, n_conds)         (MLP / VAE / flat conditioning)
#   seq_3d     -> (B, 1, n_conds)      (transformer / sequence conditioning)
#   none       -> conditions unused    (unconditional families)
CONDITIONING_LAYOUTS = frozenset({"spatial_4d", "flat_2d", "seq_3d", "none"})

# The harness values the eval can bind to the agent's ``sample()`` parameters, by
# NAME (the ConditioningFormatter + sample-arg adapter live in
# ``functional_eval``; this is the single source of truth for what those names are).
# ``conditions`` and ``conditions_tensor`` are ALIASES for the same routed conditions
# tensor so both the canonical (``conditions_tensor``) and a natural v2
# (``conditions``) spelling bind. A declared ``sample_args`` name outside this set is
# rejected at parse time -- the harness has nothing to pass for it.
SAMPLE_BINDINGS = frozenset(
    {
        "model",
        "conditions",
        "conditions_tensor",
        "n_samples",
        "latent_dim",
        "design_shape",
        "device",
    }
)

# Fields the agent MUST declare. ``latent_dim`` is optional (families like
# diffusion / autoregressive have no latent width).
_REQUIRED_FIELDS = (
    "family",
    "model_class",
    "conditioning_layout",
    "checkpoint_filename",
    "checkpoint_key",
    "artifact_suffix",
    "sample_args",
)
_STR_FIELDS = (
    "family",
    "model_class",
    "checkpoint_filename",
    "checkpoint_key",
    "artifact_suffix",
)


class AgentContractError(ValueError):
    """A candidate's ``CONTRACT`` declaration is missing or malformed.

    Carries an actionable message so the agent (or a human) can fix the
    declaration; the eval surfaces it rather than failing opaquely later.
    """


@dataclasses.dataclass(frozen=True)
class AgentContract:
    """A validated, agent-declared model interface (T6 v2).

    Attributes:
        family: The agent's family name (free-form, e.g. ``"cvae_flat"``). Used
            for reporting + the (later) gating novelty check, NOT for handler
            dispatch (v2 is manifest-free).
        model_class: Top-level class name in the candidate module to instantiate
            / load the checkpoint into (the eval does ``getattr(module, ...)``).
            The class MUST accept the standardized positional constructor
            ``(latent_dim, n_conds, design_shape)`` -- the manifest-free build path
            instantiates it directly with those three positional args (it cannot go
            through ``construct_model``'s family dispatch, which only knows the built-in
            engiopt families, not agent-declared ones).
        conditioning_layout: One of :data:`CONDITIONING_LAYOUTS` -- how the raw
            ``(B, n_conds)`` conditions tensor is reshaped before ``sample()``.
        checkpoint_filename: File the training run saved inside the wandb artifact
            (e.g. ``"model.pth"``).
        checkpoint_key: Key in the saved ``state_dict`` dict holding the model's
            weights (e.g. ``"model"`` / ``"generator"``).
        artifact_suffix: The ``<type>`` in the ``{problem}_{algo}_<type>`` wandb
            artifact name the run logged under (e.g. ``"model"``).
        sample_args: Ordered argument names the agent's top-level ``sample()``
            expects; the eval binds harness values to these by NAME (not position),
            so a declared subset in any order is fine. Every name must be one of
            :data:`SAMPLE_BINDINGS` -- the harness has nothing to pass otherwise, so a
            stray name is rejected at parse time.
        latent_dim: Latent width if the family uses one, else ``None``. A declared
            hint for reporting / a later consistency check -- NOT what the build uses.
            The eval builds the model with the ``latent_dim`` logged in the training
            run's wandb config (authoritative: it matches the saved checkpoint), so a
            divergence between this declaration and the run config is currently not
            reconciled (reserved for a later PR).
    """

    family: str
    model_class: str
    conditioning_layout: str
    checkpoint_filename: str
    checkpoint_key: str
    artifact_suffix: str
    sample_args: tuple[str, ...]
    latent_dim: int | None = None


def parse_agent_contract(source: str) -> AgentContract:
    """Parse + validate a top-level ``CONTRACT = {...}`` from candidate source.

    Static only: extracts the literal via ``ast`` and ``ast.literal_eval`` -- the
    candidate is never imported or executed. Unknown keys are ignored (forward
    compatible). Raises :class:`AgentContractError` with an actionable message on
    any missing / mis-typed field.
    """
    contract = _extract_contract_literal(source)

    missing = [k for k in _REQUIRED_FIELDS if k not in contract]
    if missing:
        raise AgentContractError(
            f"CONTRACT is missing required field(s): {missing}. "
            f"Required: {list(_REQUIRED_FIELDS)}."
        )

    for key in _STR_FIELDS:
        value = contract[key]
        if not isinstance(value, str) or not value:
            raise AgentContractError(
                f"CONTRACT.{key} must be a non-empty str, got {value!r}."
            )

    layout = contract["conditioning_layout"]
    if layout not in CONDITIONING_LAYOUTS:
        raise AgentContractError(
            f"CONTRACT.conditioning_layout={layout!r} is not one of "
            f"{sorted(CONDITIONING_LAYOUTS)}."
        )

    sample_args = contract["sample_args"]
    if not isinstance(sample_args, (list, tuple)) or not sample_args:
        raise AgentContractError(
            "CONTRACT.sample_args must be a non-empty list of the sample() "
            f"argument names, got {sample_args!r}."
        )
    if not all(isinstance(a, str) and a for a in sample_args):
        raise AgentContractError(
            f"CONTRACT.sample_args must be a list of non-empty str, got {sample_args!r}."
        )
    unbindable = [a for a in sample_args if a not in SAMPLE_BINDINGS]
    if unbindable:
        raise AgentContractError(
            f"CONTRACT.sample_args names {unbindable} the harness cannot bind. "
            f"sample() arguments must be drawn from {sorted(SAMPLE_BINDINGS)}."
        )

    latent_dim = contract.get("latent_dim")
    # bool is an int subclass -- reject True/False, which are never a latent width;
    # require a positive width (0 / negative would only blow up later at load time).
    if latent_dim is not None and (
        not isinstance(latent_dim, int)
        or isinstance(latent_dim, bool)
        or latent_dim <= 0
    ):
        raise AgentContractError(
            f"CONTRACT.latent_dim must be a positive int or omitted, got {latent_dim!r}."
        )

    return AgentContract(
        family=contract["family"],
        model_class=contract["model_class"],
        conditioning_layout=layout,
        checkpoint_filename=contract["checkpoint_filename"],
        checkpoint_key=contract["checkpoint_key"],
        artifact_suffix=contract["artifact_suffix"],
        sample_args=tuple(sample_args),
        latent_dim=latent_dim,
    )


def _extract_contract_literal(source: str) -> dict:
    """Return the module-level ``CONTRACT = <dict literal>`` from ``source``.

    Only a top-level assignment (plain ``CONTRACT = {...}`` or annotated
    ``CONTRACT: dict = {...}``) to the bare name ``CONTRACT`` is considered, and
    its value must be a pure literal (``ast.literal_eval``) -- no names, calls, or
    comprehensions -- so parsing stays exec-free and deterministic.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise AgentContractError(f"candidate source does not parse: {exc}") from exc

    for node in tree.body:  # module top level only
        value_node = _contract_value_node(node)
        if value_node is None:
            continue
        try:
            value = ast.literal_eval(value_node)
        except (ValueError, SyntaxError, TypeError) as exc:
            raise AgentContractError(
                "CONTRACT must be a literal dict (str / int / list values only), "
                f"not a computed expression: {exc}."
            ) from exc
        if not isinstance(value, dict):
            raise AgentContractError(
                f"CONTRACT must be a dict literal, got {type(value).__name__}."
            )
        return value

    raise AgentContractError(
        "no top-level `CONTRACT = {...}` declaration found in the candidate."
    )


def _contract_value_node(node: ast.stmt) -> ast.expr | None:
    """Value expr of a top-level ``CONTRACT = ...`` / ``CONTRACT: T = ...``.

    Handles both plain (:class:`ast.Assign`) and annotated (:class:`ast.AnnAssign`,
    e.g. ``CONTRACT: dict = {...}``) assignments -- an agent writing a type
    annotation shouldn't get a misleading "not found" error. Returns ``None`` for
    anything else, including a bare annotation with no value (``CONTRACT: dict``).
    """
    if isinstance(node, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == "CONTRACT" for t in node.targets
    ):
        return node.value
    if (
        isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "CONTRACT"
        and node.value is not None
    ):
        return node.value
    return None


def try_parse_agent_contract(source: str) -> AgentContract | None:
    """Like :func:`parse_agent_contract`, but return ``None`` when NO top-level
    ``CONTRACT`` is declared (a v1 / canonical candidate).

    Absence (the eval should fall back to the registered contract) is distinct
    from a present-but-malformed ``CONTRACT`` (which still raises
    :class:`AgentContractError` so the agent gets an actionable error).

    Note: a top-level ``CONTRACT`` binding is effectively RESERVED. A v1 / canonical
    candidate that coincidentally binds a module-level ``CONTRACT`` to anything but a
    valid contract dict is routed here and will raise, rather than silently falling
    back to the registry -- v1 candidates must not use that name at module scope.
    """
    if not _has_contract_declaration(source):
        return None
    return parse_agent_contract(source)


def _has_contract_declaration(source: str) -> bool:
    """True iff ``source`` has a top-level ``CONTRACT = ...`` / ``CONTRACT: T = ...``.

    Only checks for the *presence* of the assignment node (not that its value is a
    valid literal) -- a present-but-malformed value is left for
    :func:`parse_agent_contract` to reject with a specific message. Source that
    fails to parse is treated as "no declaration" (the candidate fails elsewhere).
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return any(_contract_value_node(node) is not None for node in tree.body)
