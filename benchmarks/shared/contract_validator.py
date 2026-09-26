"""Cross-file contract validator for the training-code-generation benchmark.

Four cross-file invariants tie an agent-produced training file to the
evaluation that scores it: ``python -m engiopt.evaluate`` on the canonical
track (fed the W&B checkpoint ``evaluate_model`` stages; relies on 3 and 4)
and ``functional_eval`` on the functional track (which also rebuilds the
candidate's own class; relies on all four). Before EngiOpt PR #75 the
counterpart was the per-algorithm `evaluate_*.py` eval companion. A trained
model that violates one is unscoreable on the track that relies on it -- the
evaluation fails to find, rebuild, or load the model before any metric runs,
even though the training itself completed. This validator makes those
violations visible at template-authoring time and provides the structured
judgment used by the `eval_contract_violated` scorer dimension.

The four contracts (instantiated below for the canonical
``(beams2d, cgan_cnn_2d)`` pair via :data:`DEFAULT_PROBLEM` /
:data:`DEFAULT_CONTRACT`; the same checks parameterise on any
(problem, algorithm) the contracts data model can express):

  1. SYMBOL          -- the algorithm's primary model class
                          (``contract.class_names[contract.primary_model_type]``)
                          is importable by name from the candidate.
  2. SIGNATURE       -- the primary class's constructor takes the
                          family's canonical kwargs (``(latent_dim,
                          n_conds, design_shape)`` for cgan,
                          ``(latent_dim, design_shape)`` for gan, ...).
  3. CHECKPOINT      -- (a) the model's ``state_dict`` round-trips via
                          ``torch.save({<checkpoint_key>: ...})`` +
                          ``load_state_dict``, AND (b) the source file
                          actually saves under the
                          ``contract.effective_primary_checkpoint_key``
                          (defaults to ``primary_model_type``; can
                          diverge -- e.g. ``cgan_cnn_3d`` saves under
                          ``"generator"`` while its checkpoint file is
                          ``generator_3d.pth``).
  4. ARTIFACT NAME   -- the source file logs a wandb artifact whose name
                          ends in ``_<primary_model_type>`` and aliases
                          the run with a ``seed_{seed}`` tag.

The class-level check on contract 3 catches a malformed class; the
source-level check catches the case where the class is fine but the
B8 checkpoint block was dropped or renamed (a real failure mode where a
smaller model saved the checkpoint under the wrong key or omitted the
save entirely).

Usage as a CLI:

    python -m benchmarks.shared.contract_validator \
        path/to/agent_produced_training_file.py \
        [--problem beams2d --algorithm cgan_cnn_2d]

Usage as a library:

    from benchmarks.shared.contract_validator import (
        validate, ValidationReport,
    )

    report = validate(Path("candidate.py"))
    eval_contract_violated = 0 if report.ok else 1
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import re
import sys
import tempfile
import traceback
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch as th

from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST, AlgorithmContract
from benchmarks.shared.family_handlers import family_uses_n_conds
from benchmarks.shared.functional_adapter import (
    AgentInterfaceError,
    bind_sample_args,
    build_model_from_contract,
    harness_bindings,
    route_conditions,
)
from benchmarks.shared.problem_contracts import PROBLEM_MANIFEST, ProblemContract

# The default :class:`ProblemContract` every check is parameterised
# against. Auto-introspected from engibench: for ``beams2d`` this
# resolves to ``design_shape=(50, 100)`` and ``n_conds=4`` -- so the
# values track engibench upstream automatically, including renaming a
# condition field or shipping ``beams2d_v2``. ``beams2d`` is the
# default because it's the first (and currently only) problem the
# training-code benchmark targets end-to-end; pass ``problem=`` to
# :func:`validate` to validate against any other entry in
# :data:`PROBLEM_MANIFEST`.
#
# ``PROBLEM_MANIFEST`` is empty when engibench is unavailable -- same
# defensive pattern as :data:`DEFAULT_CONTRACT` below.
_DEFAULT_PROBLEM_ID = "beams2d"
try:
    DEFAULT_PROBLEM: ProblemContract = PROBLEM_MANIFEST[_DEFAULT_PROBLEM_ID]
except KeyError as _missing_problem_exc:  # pragma: no cover - misconfig guard
    msg = (
        f"PROBLEM_MANIFEST has no {_DEFAULT_PROBLEM_ID!r} entry. The "
        "training-code benchmark requires engibench installed (it's a "
        "hard dependency in pyproject.toml). If engibench IS installed "
        f"and {_DEFAULT_PROBLEM_ID} was still skipped, "
        "introspect_engibench_problem logged the reason at import time "
        "-- check stderr."
    )
    raise RuntimeError(msg) from _missing_problem_exc

# Probe value the validator passes to the candidate's constructor to
# check it builds. NOT a problem fact and NOT algorithm-specific
# either: every cgan/gan-family adapter's ``build`` reads
# ``latent_dim`` from the checkpoint's run config (for us, the wandb
# run config -- staged as ``run_config.json`` on the canonical track,
# read directly by ``functional_eval``), so the trained model carries
# its own value. We match engiopt's
# ``generators/cgan_cnn_2d/cgan_cnn_2d.py`` ``Args.latent_dim`` default
# (critically 32, not the DCGAN-paper 100) so the validator doesn't
# falsely reject a candidate that specialised its generator for the
# reference's 32-dim latent space. This could later move to an
# ``AlgorithmContract.default_latent_dim`` field so each engiopt
# algorithm carries its own canonical probe value; 32 is the right
# default for every algorithm currently validated.
PROBE_LATENT_DIM = 32

# The default :class:`AlgorithmContract` every check is parameterised
# against. Identifies WHICH wandb model_type to look for (``"generator"``
# for cgan_cnn_2d) and WHICH Python class to import (``"Generator"``);
# the cross-file string conventions everywhere else in this file derive
# from those two facts. Defaulting to ``cgan_cnn_2d`` is the first
# algorithm the training-code benchmark validates end-to-end; pass
# ``contract=`` to :func:`validate` to target any other entry in
# :data:`ALGORITHM_MANIFEST` (the dispatcher in ``family_handlers`` routes
# each family to its handler).
#
# ``ALGORITHM_MANIFEST`` is empty when engiopt is unavailable -- engiopt
# is a hard dependency in ``pyproject.toml`` so this only fires in a
# misconfigured environment, but a bare ``KeyError`` would leave the
# cause invisible. Raise a clear ``RuntimeError`` instead that names the
# fix (install engiopt) and the diagnostic surface (the import-time
# warning logged by ``algorithm_contracts._build_manifest``). We
# deliberately do *not* fall back to a hard-coded contract literal: that
# would create a second source of truth that silently drifts when engiopt
# renames classes or model_types upstream, defeating the point of
# building contracts from engiopt's own declarations.
_DEFAULT_ALGORITHM_ID = "cgan_cnn_2d"
try:
    DEFAULT_CONTRACT: AlgorithmContract = ALGORITHM_MANIFEST[_DEFAULT_ALGORITHM_ID]
except KeyError as _missing_contract_exc:  # pragma: no cover - misconfig guard
    msg = (
        f"ALGORITHM_MANIFEST has no {_DEFAULT_ALGORITHM_ID!r} entry. "
        "The training-code benchmark requires engiopt installed (it's "
        "a hard dependency in pyproject.toml). If engiopt IS installed "
        f"and {_DEFAULT_ALGORITHM_ID} was still skipped, "
        "algorithm_contracts._build_manifest logged why at import time "
        "-- check stderr, or its _FAMILY / OVERRIDES entry."
    )
    raise RuntimeError(msg) from _missing_contract_exc

# Source-level pattern: matches the ``seed_<int>`` or ``seed_{...}``
# alias the training templates attach to the wandb artifact (as engiopt's
# own scripts did before EngiOpt PR #75). Not contract-derived -- the
# seed-alias convention is the same for every algorithm.
_SEED_ALIAS_RE = re.compile(r"seed_(?:\d+|\{)")


def _build_artifact_name_re(model_type: str) -> re.Pattern[str]:
    """Build the per-contract artifact-name pattern.

    Matches the canonical wandb-artifact suffix
    (``..._<model_type>"`` / ``..._<model_type>'`` / ``..._<model_type>:``)
    while rejecting substring noise like ``optimizer_<model_type>`` or
    ``"optimizer_<model_type>":``. The negative lookbehind requires the
    ``_<model_type>`` to start at a non-identifier boundary, so the only
    matches are f-string interpolations like
    ``f"{...}_<model_type>"`` -- the exact shape the training templates
    use (and engiopt's training scripts used before EngiOpt PR #75).
    """
    return re.compile(rf"""(?<![A-Za-z0-9_])_{re.escape(model_type)}["':]""")


def _dict_has_string_key(node: ast.Dict, key: str) -> bool:
    """Return True iff ``node`` has a string-constant key equal to ``key``."""
    return any(isinstance(k, ast.Constant) and k.value == key for k in node.keys)


def _file_saves_dict_with_key(src: str, model_type: str) -> bool:
    """Return True iff some ``torch.save`` / ``th.save`` call saves a dict with key ``model_type``.

    ``model_type`` is the per-algorithm dict key the evaluation loads
    (engiopt's adapter ``build`` on the canonical track,
    ``functional_eval._build_and_load`` on the functional one):
    ``"generator"`` for cGAN/GAN, ``"model"`` for diffusion, ``"vqgan"`` /
    ``"transformer"`` / etc. for VQ-GAN. Comes from
    ``AlgorithmContract.effective_primary_checkpoint_key``.

    Two accepted shapes (the only ones engiopt's B8 convention actually uses):

      * **Inline**:  ``torch.save({"<model_type>": ..., ...}, ckpt_path)``
      * **Variable-bound**:
            ``ckpt = {"<model_type>": ..., ...}``
            ``torch.save(ckpt, ckpt_path)``

    For the variable-bound case we do a single-assignment scan: any
    top-level ``ast.Assign`` whose target is a bare ``Name`` and whose
    value is a Dict literal contributes the dict's string keys to a
    ``bindings`` table; a later ``torch.save(<name>, ...)`` call is
    matched against that table.

    Stricter than the earlier "any dict literal with a matching key
    anywhere in the file" check (the issue Copilot's PR review
    flagged): an unrelated ``_doc = {"generator": "DCGAN reference"}``
    no longer satisfies the contract on its own -- the dict must
    actually flow into a ``torch.save`` call.

    Known false-negatives (acceptable for engiopt's B8 convention,
    documented so a future tightening pass knows where to look):

      * Dict built incrementally (``ckpt = {}; ckpt[<model_type>] = ...``).
      * Dict reassigned through more than one variable
        (``a = {...}; b = a; torch.save(b, ...)``).
      * Conditional / branched assignments.
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False

    # Pass 1: gather single-assignment bindings of bare names to Dict literals.
    bindings: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        if not isinstance(node.value, ast.Dict):
            continue
        varname = node.targets[0].id
        bindings[varname] = {
            k.value
            for k in node.value.keys
            if isinstance(k, ast.Constant) and isinstance(k.value, str)
        }

    # Pass 2: find torch.save / th.save calls and check the first arg.
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr != "save":
            continue
        if not isinstance(func.value, ast.Name) or func.value.id not in ("torch", "th"):
            continue
        if not node.args:
            continue
        first = node.args[0]
        if isinstance(first, ast.Dict) and _dict_has_string_key(first, model_type):
            return True
        if isinstance(first, ast.Name) and model_type in bindings.get(first.id, set()):
            return True
    return False


def _collect_wandb_aliases(tree: ast.AST) -> set[str]:
    """Return the set of names that refer to the wandb module in this file.

    Handles plain and aliased imports:

      * ``import wandb``                  → ``{"wandb"}``
      * ``import wandb as wb``            → ``{"wb"}``
      * ``import wandb as wb, foo as bar`` → ``{"wb"}``

    Used to distinguish ``wandb.Artifact(...)`` calls (which honour the
    contract) from ``foo.Artifact(...)`` calls on an unrelated namespace
    (which don't), per Copilot's PR review.

    Known false-negative: ``from wandb import Artifact, log_artifact``
    followed by bare ``Artifact(...)`` / ``log_artifact(...)`` calls.
    engiopt always uses ``import wandb`` so this is acceptable for the
    canonical case; documented here so a future tightening pass knows.
    """
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "wandb":
                    aliases.add(alias.asname or alias.name)
    return aliases


def _is_model_artifact_call(
    node: ast.AST, wandb_names: set[str], artifact_name_re: re.Pattern[str]
) -> bool:
    """True iff ``node`` is a ``<wandb>.Artifact(<name>, ...)`` call whose
    first positional argument's source matches ``artifact_name_re``
    (i.e. a name ending in ``_<model_type>``) AND whose receiver is a
    Name in ``wandb_names`` (so ``foo.Artifact("x_<model_type>")`` on
    some unrelated namespace does not count).
    """
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if not isinstance(func, ast.Attribute) or func.attr != "Artifact":
        return False
    if not isinstance(func.value, ast.Name) or func.value.id not in wandb_names:
        return False
    if not node.args:
        return False
    return bool(artifact_name_re.search(ast.unparse(node.args[0])))


def _file_logs_model_artifact(src: str, model_type: str) -> tuple[bool, bool]:
    """Detect the templates' canonical artifact-logging for the given ``model_type``.

    Returns ``(has_artifact_call, has_seed_alias)``. Both must be True
    for contract 4 to pass. Anchoring the check to AST structure means
    a docstring or comment can't satisfy the contract on its own, and
    -- crucially -- ``has_seed_alias`` is tied to the *same artifact*
    that ``has_artifact_call`` matched, not to any ``log_artifact``
    call anywhere in the file.

      * ``has_artifact_call`` is True iff there exists a
        ``wandb.Artifact(<name>, ...)`` call whose first positional
        argument's source matches the contract's artifact-name pattern
        -- typically an f-string ending in ``_<model_type>``.
      * ``has_seed_alias`` is True iff there exists a
        ``wandb.log_artifact(<artifact>, ..., aliases=[<seed-pattern>])``
        call where ``<artifact>`` either:
          1. inlines a matching ``wandb.Artifact(...)`` call, OR
          2. is an ``ast.Name`` whose single-assignment binding (scanned
             over the module) points at a matching ``wandb.Artifact(...)``
             call.
        The aliases value's source must match ``_SEED_ALIAS_RE``
        (``seed_{...}`` or ``seed_<int>``).

    Tying the seed alias to the specific primary-model artifact closes
    the gap Copilot's PR review flagged: a candidate that logs the
    primary artifact without a seed alias and tags an unrelated
    artifact (e.g. the discriminator) with ``seed_{seed}`` no longer
    passes.

    Known false-negatives (documented for a future tightening pass --
    none of these are shapes engiopt's B8 convention uses):

      * Artifact bound via a multi-hop chain (``a = wandb.Artifact(...);
        b = a; wandb.log_artifact(b, ...)``).
      * Artifact name held in a string variable and passed in
        (``name = f"..._<model_type>"; wandb.Artifact(name, ...)``).
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False, False

    wandb_names = _collect_wandb_aliases(tree)
    if not wandb_names:
        # File doesn't `import wandb` at all -- the contract is by
        # definition unsatisfied, and the receiver-aware helpers below
        # would short-circuit on every node anyway.
        return False, False

    artifact_name_re = _build_artifact_name_re(model_type)
    model_artifact_vars = _collect_model_artifact_vars(
        tree, wandb_names, artifact_name_re
    )
    has_artifact = bool(model_artifact_vars) or _has_model_artifact_call(
        tree, wandb_names, artifact_name_re
    )
    has_seed_alias = _has_linked_seed_alias(
        tree, model_artifact_vars, wandb_names, artifact_name_re
    )
    return has_artifact, has_seed_alias


def _collect_model_artifact_vars(
    tree: ast.AST, wandb_names: set[str], artifact_name_re: re.Pattern[str]
) -> set[str]:
    """Names bound by ``<name> = wandb.Artifact(<matching-name>, ...)``.

    The binding lets the seed-alias check connect a
    ``log_artifact(<name>, aliases=...)`` call back to the specific
    Artifact constructor it refers to.
    """
    bound: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        if _is_model_artifact_call(node.value, wandb_names, artifact_name_re):
            bound.add(node.targets[0].id)
    return bound


def _has_model_artifact_call(
    tree: ast.AST, wandb_names: set[str], artifact_name_re: re.Pattern[str]
) -> bool:
    """True iff any ``wandb.Artifact(..._<model_type>...)`` call exists (assigned or inline)."""
    return any(
        _is_model_artifact_call(node, wandb_names, artifact_name_re)
        for node in ast.walk(tree)
    )


def _has_linked_seed_alias(
    tree: ast.AST,
    model_artifact_vars: set[str],
    wandb_names: set[str],
    artifact_name_re: re.Pattern[str],
) -> bool:
    """True iff some ``log_artifact(<model-artifact>, ..., aliases=[seed_...])`` exists.

    ``<model-artifact>`` is either an ``ast.Name`` in
    ``model_artifact_vars`` or an inline matching ``wandb.Artifact(...)``
    call. The seed regex is applied to the source of the ``aliases=``
    kwarg only.
    """
    for node in ast.walk(tree):
        if not _is_log_artifact_call_referring_to_model(
            node, model_artifact_vars, wandb_names, artifact_name_re
        ):
            continue
        # `_is_log_artifact_call_referring_to_model` already verified
        # node is an `ast.Call`; the isinstance below narrows the type for
        # mypy so the `_log_artifact_has_seed_alias(node)` call typechecks.
        assert isinstance(node, ast.Call)
        if _log_artifact_has_seed_alias(node):
            return True
    return False


def _is_log_artifact_call_referring_to_model(
    node: ast.AST,
    model_artifact_vars: set[str],
    wandb_names: set[str],
    artifact_name_re: re.Pattern[str],
) -> bool:
    """True iff ``node`` is ``<wandb>.log_artifact(<model-artifact>, ...)``.

    Receiver must be a Name bound to the wandb module (so
    ``logger.log_artifact(...)`` on some unrelated namespace does not
    count).
    """
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if not isinstance(func, ast.Attribute) or func.attr != "log_artifact":
        return False
    if not isinstance(func.value, ast.Name) or func.value.id not in wandb_names:
        return False
    if not node.args:
        return False
    first = node.args[0]
    if isinstance(first, ast.Name):
        return first.id in model_artifact_vars
    return _is_model_artifact_call(first, wandb_names, artifact_name_re)


def _log_artifact_has_seed_alias(node: ast.Call) -> bool:
    """True iff ``node`` has an ``aliases=`` kwarg whose source matches ``_SEED_ALIAS_RE``."""
    for kw in node.keywords:
        if kw.arg == "aliases":
            return bool(_SEED_ALIAS_RE.search(ast.unparse(kw.value)))
    return False


@dataclass
class ContractResult:
    """Outcome of one of the four cross-file contract checks."""

    name: str
    ok: bool
    detail: str = ""


@dataclass
class ValidationReport:
    """All four contracts plus an overall verdict.

    `ok` is True iff every named check passed. Suitable for direct use
    as the `eval_contract_violated` scorer dimension.
    """

    path: str
    ok: bool
    symbol: ContractResult
    signature: ContractResult
    checkpoint: ContractResult
    artifact_name: ContractResult
    extras: dict = field(default_factory=dict)


def _prime_engibench() -> None:
    """Force-load engibench.utils.all_problems so it gets cached.

    The engibench package runs `BUILTIN_PROBLEMS = list_problems()` at the
    top of `engibench/utils/all_problems.py`, and `list_problems()` reads
    `engibench.problems.__file__`. On Linux + Python 3.13.13 (the GitHub
    Actions hosted runner), that attribute is missing the first time the
    chain is loaded from inside a `compile`+`exec`-ed module, raising
    `AttributeError: __file__`. Calling the import here -- in the
    validator's own clean import context, before any candidate exec --
    avoids the problem: engibench's top-level initialization runs once,
    succeeds, and is cached in `sys.modules`; subsequent
    `from engibench.utils.all_problems import BUILTIN_PROBLEMS` lines
    inside candidate files become trivial dict lookups.

    Failures are tolerated quietly. If engibench itself is broken, the
    candidate's own import statement will surface the underlying error.
    """
    with contextlib.suppress(Exception):
        import engibench.utils.all_problems  # noqa: F401, PLC0415


def _import_candidate(path: Path):
    """Import a candidate file without invoking its `if __name__ == "__main__":` body.

    Uses an explicit ``compile`` + ``exec`` rather than
    ``importlib.util.spec_from_file_location`` + ``exec_module``. The
    loader-machinery path was raising ``AttributeError: __file__`` from
    inside ``exec_module`` on Linux CI (Python 3.13.13) even after
    setting ``mod.__file__`` on the freshly-constructed module --
    apparently some path in ``SourceFileLoader.exec_module`` (or one
    of the transitive imports it triggers) re-reads the attribute and
    finds it cleared. compile+exec avoids the loader entirely and
    makes module attributes purely a function of what we set on
    ``mod.__dict__`` before the exec call.

    ``sys.modules[mod_name] = mod`` is still load-bearing: Python 3.13's
    ``@dataclass`` looks up ``cls.__module__`` in ``sys.modules`` during
    ``_is_type`` and crashes with ``AttributeError: 'NoneType' object
    has no attribute '__dict__'`` if the entry is missing.
    """
    _prime_engibench()
    mod_name = f"_contract_candidate_{path.stem}"
    mod = types.ModuleType(mod_name)
    mod.__file__ = str(path)
    sys.modules[mod_name] = mod
    code = compile(path.read_text(), str(path), "exec")
    exec(code, mod.__dict__)
    return mod


def check_symbol(mod, contract: AlgorithmContract = DEFAULT_CONTRACT) -> ContractResult:
    """Contract 1: the contract's primary model class is importable by name and resolves to a class.

    ``contract.class_names[contract.primary_model_type]`` is the class
    the functional track looks up on the candidate module
    (``functional_eval._build_and_load``): ``"Generator"`` for
    cgan_cnn_2d / cgan/GAN, ``"UNet2DConditionModel"`` for
    diffusion_2d_cond, etc. The canonical track does not import it --
    ``python -m engiopt.evaluate`` rebuilds engiopt's own class.
    """
    class_name = contract.class_names[contract.primary_model_type]
    if not hasattr(mod, class_name):
        return ContractResult(
            "symbol",
            False,
            f"Module does not expose a `{class_name}` symbol at top level. "
            f"If you used the internal rename map, add `{class_name} = <internal-name>` "
            "at the module bottom.",
        )
    cls = getattr(mod, class_name)
    if not isinstance(cls, type):
        return ContractResult(
            "symbol",
            False,
            f"`{class_name}` exists but is not a class (got {type(cls).__name__}).",
        )
    return ContractResult("symbol", True, f"resolved to {cls.__qualname__}")


def check_signature(
    mod,
    *,
    latent_dim: int,
    problem: ProblemContract,
    contract: AlgorithmContract = DEFAULT_CONTRACT,
) -> ContractResult:
    """Contract 2: the primary model class's constructor takes the canonical kwargs.

    Dispatches the constructor call through
    :func:`benchmarks.shared.family_handlers.construct_model`, which
    knows each family's kwargs (``(latent_dim, n_conds, design_shape)``
    for cgan; ``(latent_dim, design_shape)`` for gan; and the diffusion,
    vqgan, and pixelcnn variants). The check passes iff the construction
    succeeds with the family-correct kwargs.
    """
    class_name = contract.class_names[contract.primary_model_type]
    model_cls = getattr(mod, class_name, None)
    if model_cls is None:
        return ContractResult("signature", False, f"skipped: no {class_name} symbol")
    # agent-declared -> the standardized (latent_dim, n_conds, design_shape) constructor;
    # registered family -> construct_model's family-correct kwargs. Same dispatch the
    # eval builds with, so validate and eval agree on how the model is constructed.
    uses_n_conds = contract.agent_declared or family_uses_n_conds(contract.family)
    how = (
        "the agent-declared (latent_dim, n_conds, design_shape) constructor"
        if contract.agent_declared
        else f"the {contract.family!r}-family kwargs"
    )
    try:
        build_model_from_contract(
            model_cls, latent_dim=latent_dim, problem=problem, contract=contract
        )
        return ContractResult(
            "signature",
            True,
            f"constructed via {how} for "
            f"{contract.algo!r} on problem {problem.problem_id!r} "
            f"(latent_dim={latent_dim}, design_shape={problem.design_shape}"
            + (f", n_conds={problem.n_conds}" if uses_n_conds else "")
            + ")",
        )
    except TypeError as e:
        return ContractResult(
            "signature",
            False,
            f"TypeError: {e}. The constructor kwargs for {how} don't match this "
            f"candidate's `{class_name}.__init__` signature.",
        )
    except Exception as e:
        return ContractResult(
            "signature",
            False,
            f"unexpected {type(e).__name__} during construction: {e}",
        )


def check_checkpoint(
    mod,
    src: str,
    *,
    latent_dim: int,
    problem: ProblemContract,
    contract: AlgorithmContract = DEFAULT_CONTRACT,
) -> ContractResult:
    """Contract 3: ``ckpt[<key>]`` round-trips AND the source saves under that key.

    Two-part check:
      (a) Class compatibility: build the primary model class (via
          :func:`construct_model`, family-aware), save a state_dict
          under :attr:`AlgorithmContract.effective_primary_checkpoint_key`,
          reload it into a fresh instance via ``load_state_dict``.
          Catches a malformed state_dict.
      (b) Source compatibility: the candidate file must literally save
          under the same key. Catches the failure where the trained
          class was fine but the B8 block was dropped -- observed when
          smaller models silently omit the checkpoint save.

    The key used is
    :attr:`AlgorithmContract.effective_primary_checkpoint_key`: for
    registry contracts, the state_dict key engiopt declares
    (``primary_state_key``) unless :data:`OVERRIDES` pins it, falling back
    to ``primary_model_type`` only for a contract that sets no key. The
    two can diverge -- ``cgan_cnn_3d`` saves under ``"generator"`` although
    its checkpoint file (and ``primary_model_type``) is ``generator_3d``.
    """
    class_name = contract.class_names[contract.primary_model_type]
    model_type = contract.effective_primary_checkpoint_key
    model_cls = getattr(mod, class_name, None)
    if model_cls is None:
        return ContractResult("checkpoint", False, f"skipped: no {class_name} symbol")

    # (a) Class-level round-trip. Same build dispatch as the eval path
    # (build_model_from_contract): construct_model for a registered family, the
    # standardized positional constructor for an agent-declared one.
    try:
        m = build_model_from_contract(
            model_cls, latent_dim=latent_dim, problem=problem, contract=contract
        )
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
            ckpt_path = Path(f.name)
        try:
            th.save({model_type: m.state_dict()}, ckpt_path)
            ckpt = th.load(ckpt_path, weights_only=True)
            if model_type not in ckpt:
                return ContractResult(
                    "checkpoint",
                    False,
                    f"round-trip lost the '{model_type}' key (torch.save / torch.load mismatch).",
                )
            build_model_from_contract(
                model_cls, latent_dim=latent_dim, problem=problem, contract=contract
            ).load_state_dict(ckpt[model_type])
        finally:
            ckpt_path.unlink(missing_ok=True)
    except Exception as e:
        return ContractResult(
            "checkpoint",
            False,
            f"class-level round-trip failed: {type(e).__name__}: {e}",
        )

    # (b) Source-level AST walk -- the file's torch.save / th.save call
    # must actually save a dict that has ``model_type`` as a key.
    # Anchored to the save call (not just any dict literal anywhere in
    # the file) so a stray unrelated dict like
    # ``_meta = {"generator": "DCGAN"}`` doesn't satisfy the contract on
    # its own.
    if not _file_saves_dict_with_key(src, model_type):
        return ContractResult(
            "checkpoint",
            False,
            "class-level round-trip passes, but no torch.save call in the source "
            f'persists a dict with a "{model_type}" key (inline or via a single-assignment '
            "variable binding). Likely the B8 checkpoint block was dropped, renamed, "
            "or saves under a different key.",
        )

    return ContractResult(
        "checkpoint",
        True,
        f'class-level round-trip + torch.save call persists a dict with the "{model_type}" key',
    )


def check_artifact_name(
    src: str, contract: AlgorithmContract = DEFAULT_CONTRACT
) -> ContractResult:
    """Contract 4: source logs a ``_<primary_model_type>`` artifact with a ``seed_{seed}`` alias.

    The exact reference the harness resolves
    (``functional_eval._artifact_path`` and
    ``src.tools.engiopt._stage_local_model_package``, both via
    ``AlgorithmContract.artifact_name``; ``evaluate_cgan_cnn_2d.py`` before
    EngiOpt PR #75) is
    ``{problem_id}_{algo}_<primary_model_type>:seed_{seed}``. We don't
    call wandb; we walk the AST for ``wandb.Artifact(...)`` and
    ``wandb.log_artifact(..., aliases=[...])`` call sites and match the
    two halves of the canonical pattern against those argument
    expressions only. Anchoring the check to real call sites means a
    docstring, comment, or unrelated string literal can't satisfy the
    contract on its own (the failure mode Copilot's PR review flagged
    when the patterns were grepped from anywhere in the source).
    """
    model_type = contract.primary_model_type
    has_artifact, has_seed_alias = _file_logs_model_artifact(src, model_type)
    if not has_artifact:
        return ContractResult(
            "artifact_name",
            False,
            f"no `wandb.Artifact(...)` call with a `_{model_type}`-suffixed name found in source. "
            "Eval companions resolve the wandb artifact by this exact suffix.",
        )
    if not has_seed_alias:
        return ContractResult(
            "artifact_name",
            False,
            f"`_{model_type}` artifact call found, but no `wandb.log_artifact(<{model_type}_artifact>, "
            "..., aliases=[...])` call ties a `seed_{seed}` alias to that specific artifact. "
            f"Eval companions look up the {model_type} artifact by `seed_{{seed}}` alias -- an alias "
            "attached to a different artifact doesn't satisfy contract 4.",
        )
    return ContractResult(
        "artifact_name",
        True,
        f"found `wandb.Artifact(..._{model_type}...)` call and a matching "
        f"`log_artifact(<{model_type}>, ..., aliases=[seed_...])`",
    )


# Probe size + numerical tolerance for the functional-track SAMPLE check. Two
# samples is the minimum that still exercises a batched forward; the tolerance
# absorbs a sampler whose final activation lands a hair outside [0, 1] (e.g. a
# tanh mapped to [0, 1] with float rounding).
_SAMPLE_PROBE_N = 2
_SAMPLE_RANGE_TOL = 1e-3


def check_sample(  # noqa: PLR0911 -- one return per failure mode by design
    mod,
    *,
    latent_dim: int = PROBE_LATENT_DIM,
    problem: ProblemContract = DEFAULT_PROBLEM,
    contract: AlgorithmContract = DEFAULT_CONTRACT,
) -> ContractResult:
    """Functional-track SAMPLE contract: the module exposes a usable ``sample()``.

    The ``*-func`` tiers ask the agent to author the generation procedure as a
    top-level ``sample(model, conditions_tensor, n_samples, latent_dim,
    design_shape, device)`` that returns designs of shape ``(n, *design_shape)``
    in the ``[0, 1]`` design space. This check builds a tiny untrained model (via
    :func:`~benchmarks.shared.functional_adapter.build_model_from_contract`), routes
    the probe conditions into the contract's declared layout, binds ``sample()``'s
    args by name, and runs a 2-sample forward on the CPU -- a few milliseconds -- so
    the dominant failure (wrong output shape / out-of-space values) is caught *before*
    the 600s local-dryrun subprocess and long before a cluster run. The canonical
    track never calls this.

    A torch-tensor return is tolerated (converted via ``detach().cpu().numpy()``),
    matching :func:`src.tools.functional_eval.sample_designs` so a candidate that
    passes here also scores at eval time.
    """
    sampler = getattr(mod, "sample", None)
    if not callable(sampler):
        return ContractResult(
            "sample",
            False,
            "no top-level callable `sample(model, conditions_tensor, n_samples, "
            "latent_dim, design_shape, device)`. The functional tiers require it "
            "at module scope (next to the `Generator` alias).",
        )

    class_name = contract.class_names[contract.primary_model_type]
    model_cls = getattr(mod, class_name, None)
    if model_cls is None:
        return ContractResult(
            "sample", False, f"skipped: no {class_name} symbol to sample from"
        )

    # Build the probe model in its OWN try so a model __init__ failure is reported
    # as a construction error, not misattributed to sample(). (In the
    # validate_training_script flow a broken constructor is already caught by the
    # signature/forward checks; this keeps the standalone helper's message honest.)
    try:
        model = build_model_from_contract(
            model_cls, latent_dim=latent_dim, problem=problem, contract=contract
        )
        model.eval()
    except Exception as e:  # construction may raise anything
        return ContractResult(
            "sample",
            False,
            f"could not construct {class_name} to probe sample(): "
            f"{type(e).__name__}: {e}",
        )

    # Route the raw (B, n_conds) probe conditions into the contract's declared layout
    # and bind sample()'s args by name -- the IDENTICAL adapter the eval path uses, so a
    # candidate that passes here is exercised through the same interface it is scored
    # through (spatial_4d for cgan/v1 -> (B, n_conds, 1, 1), unchanged). Zeros make this
    # a shape/space smoke test: a conditioning-DEPENDENT shape bug won't surface here (it
    # would under the real dataset conditions at eval time) -- acceptable for a pre-flight.
    conditions = route_conditions(
        th.zeros((_SAMPLE_PROBE_N, problem.n_conds)), contract.conditioning_layout
    )
    available = harness_bindings(
        model,
        conditions,
        n_samples=_SAMPLE_PROBE_N,
        latent_dim=latent_dim,
        design_shape=problem.design_shape,
        device=th.device("cpu"),
    )
    try:
        bound = bind_sample_args(sampler, available)
    except AgentInterfaceError as e:
        return ContractResult(
            "sample", False, f"sample() has an interface the harness cannot bind: {e}"
        )
    try:
        out = sampler(**bound)
    except Exception as e:  # the agent's sampler may raise anything
        return ContractResult(
            "sample", False, f"sample() raised: {type(e).__name__}: {e}"
        )

    if hasattr(out, "detach"):  # tolerate a torch tensor (possibly on GPU / grad)
        out = out.detach().cpu().numpy()
    try:
        arr = np.asarray(out, dtype=float)
    except (TypeError, ValueError) as e:
        return ContractResult(
            "sample", False, f"sample() did not return an array-like of designs: {e}"
        )

    expected = (_SAMPLE_PROBE_N, *tuple(problem.design_shape))
    if arr.shape != expected:
        return ContractResult(
            "sample",
            False,
            f"sample() returned shape {arr.shape}, expected {expected} "
            "(n_samples, *design_shape).",
        )
    if not np.isfinite(arr).all():
        return ContractResult(
            "sample", False, "sample() returned non-finite values (nan/inf)."
        )
    # Deliberately STRICTER than eval (sample_designs only checks shape +
    # finiteness): topology densities must lie in [0, 1], so we pre-flight that
    # here. The implication is one-directional -- passing this guarantees the
    # eval-time shape/finiteness contract, while _SAMPLE_RANGE_TOL absorbs float
    # fuzz at a tanh->[0, 1] boundary.
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if lo < -_SAMPLE_RANGE_TOL or hi > 1.0 + _SAMPLE_RANGE_TOL:
        return ContractResult(
            "sample",
            False,
            f"sample() outputs fall outside the [0, 1] design space "
            f"(min={lo:.3g}, max={hi:.3g}); clip/normalize before returning.",
        )
    return ContractResult("sample", True, f"returned {arr.shape} in [0, 1]")


def validate_with_module(  # noqa: PLR0913
    path: Path,
    *,
    latent_dim: int = PROBE_LATENT_DIM,
    n_conds: int | None = None,
    design_shape: tuple[int, ...] | None = None,
    contract: AlgorithmContract = DEFAULT_CONTRACT,
    problem: ProblemContract = DEFAULT_PROBLEM,
) -> tuple[ValidationReport, types.ModuleType | None]:
    """Run all four contract checks AND return the imported candidate module.

    Identical contract logic to :func:`validate`, but also returns the
    imported module so a caller can run *additional* checks on it (e.g. a
    generator forward pass) without importing -- and re-executing -- the
    candidate a second time. The module is ``None`` iff the import failed,
    in which case the report carries the import error exactly as
    :func:`validate` describes.

    ``problem`` supplies the default ``n_conds`` and ``design_shape``;
    pass an explicit ``n_conds=`` / ``design_shape=`` to override the
    contract-derived value (the CLI uses this to honour ``--n-conds`` /
    ``--design-shape`` flags). Pass a different ``problem=`` to validate
    against a different engibench problem entirely.

    Returns a ``(report, module)`` tuple.
    """
    # If the caller overrode any of the problem-derived shape facts via
    # kwargs (the CLI path uses ``--n-conds`` / ``--design-shape``), build
    # an effective ``ProblemContract`` so the downstream checks see a
    # single self-consistent source of truth instead of mismatched
    # parallel kwargs.
    if n_conds is not None or design_shape is not None:
        problem = ProblemContract(
            problem_id=problem.problem_id,
            design_shape=design_shape
            if design_shape is not None
            else problem.design_shape,
            n_conds=n_conds if n_conds is not None else problem.n_conds,
        )
    path = Path(path)
    src = path.read_text() if path.exists() else ""

    try:
        mod = _import_candidate(path)
    except Exception as e:
        # Build one failed ContractResult per dynamic contract so each
        # report field's `name` matches the field it lives in. The shared
        # detail string carries the import error -- the cause is the same,
        # but consumers that iterate `(r.name, r.ok)` over the report
        # (and the CLI's print loop) get the contract identity right
        # instead of three confusing "import: FAIL" rows.
        detail = f"{type(e).__name__}: {e}"
        report = ValidationReport(
            path=str(path),
            ok=False,
            symbol=ContractResult("symbol", False, detail),
            signature=ContractResult("signature", False, detail),
            checkpoint=ContractResult("checkpoint", False, detail),
            # Static AST walk; informative even when the dynamic checks
            # are blocked by an import failure.
            artifact_name=check_artifact_name(src, contract),
            extras={"import_error": traceback.format_exc(limit=4)},
        )
        return report, None

    symbol = check_symbol(mod, contract)
    signature = check_signature(
        mod, latent_dim=latent_dim, problem=problem, contract=contract
    )
    checkpoint = check_checkpoint(
        mod, src, latent_dim=latent_dim, problem=problem, contract=contract
    )
    artifact = check_artifact_name(src, contract)

    report = ValidationReport(
        path=str(path),
        ok=all(r.ok for r in (symbol, signature, checkpoint, artifact)),
        symbol=symbol,
        signature=signature,
        checkpoint=checkpoint,
        artifact_name=artifact,
    )
    return report, mod


def validate(  # noqa: PLR0913
    path: Path,
    *,
    latent_dim: int = PROBE_LATENT_DIM,
    n_conds: int | None = None,
    design_shape: tuple[int, ...] | None = None,
    contract: AlgorithmContract = DEFAULT_CONTRACT,
    problem: ProblemContract = DEFAULT_PROBLEM,
) -> ValidationReport:
    """Run all four contract checks on a candidate training file.

    Returns a ValidationReport with ``ok=True`` iff every contract passes.
    On an import failure, the three dynamic checks (``symbol``,
    ``signature``, ``checkpoint``) are marked failed with the import
    error as their ``detail`` while the static ``artifact_name`` check
    still runs against the source text (it only needs ``ast.parse``,
    not module exec). The import traceback is stored under
    ``extras["import_error"]``.

    ``problem`` supplies the default shape facts (``n_conds`` /
    ``design_shape``); pass an explicit ``problem=`` to validate against
    a different engibench problem, or override the individual kwargs to
    keep ``problem`` but force a specific value (the CLI uses this).

    Thin wrapper over :func:`validate_with_module` that discards the
    module -- use that function directly when you also need the imported
    module (and want to avoid re-importing the candidate).
    """
    report, _ = validate_with_module(
        path,
        latent_dim=latent_dim,
        n_conds=n_conds,
        design_shape=design_shape,
        contract=contract,
        problem=problem,
    )
    return report


def _print_report(report: ValidationReport) -> None:
    for r in (report.symbol, report.signature, report.checkpoint, report.artifact_name):
        status = "PASS" if r.ok else "FAIL"
        print(f"  {r.name:>13}: {status}  {r.detail}")
    print(f"\noverall: {'PASS' if report.ok else 'FAIL'}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Validate the four cross-file contracts on a candidate training file."
    )
    ap.add_argument("path", help="Path to a candidate training file (a single .py).")
    ap.add_argument("--latent-dim", type=int, default=PROBE_LATENT_DIM)
    # ``--problem`` selects which engibench problem's shape facts to use
    # as defaults. ``--n-conds`` / ``--design-shape`` override the
    # problem's values when given explicitly (useful for ad-hoc probes).
    ap.add_argument(
        "--problem",
        default=_DEFAULT_PROBLEM_ID,
        choices=sorted(PROBLEM_MANIFEST),
        help="engibench problem whose design_shape/n_conds the validator uses",
    )
    # ``--algorithm`` selects which engiopt algorithm contract drives
    # the symbol / signature / checkpoint / artifact-name conventions
    # (class name, primary_model_type, family). The family-handler
    # dispatcher routes the construction + forward to the right shape.
    ap.add_argument(
        "--algorithm",
        default=_DEFAULT_ALGORITHM_ID,
        choices=sorted(ALGORITHM_MANIFEST),
        help="engiopt algorithm whose AlgorithmContract drives the four cross-file checks",
    )
    ap.add_argument("--n-conds", type=int, default=None)
    ap.add_argument(
        "--design-shape",
        type=int,
        nargs="+",
        default=None,
        metavar="D",
        help="design tensor shape, e.g. `--design-shape 50 100` (2D) or `--design-shape 51 51 51` (3D)",
    )
    args = ap.parse_args()

    problem = PROBLEM_MANIFEST[args.problem]
    contract = ALGORITHM_MANIFEST[args.algorithm]
    report = validate(
        Path(args.path),
        latent_dim=args.latent_dim,
        n_conds=args.n_conds,  # None -> problem.n_conds
        design_shape=tuple(args.design_shape) if args.design_shape else None,
        contract=contract,
        problem=problem,
    )
    _print_report(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
