"""Cross-file contract validator for the training-code-generation benchmark.

`extension_report.pdf` section 4 names four invariants that tie an
agent-produced training file to its `evaluate_*.py` companion. A trained
model that violates any of them is unscoreable -- the eval companion
crashes before `metrics.metrics(...)` runs, even though the training
itself completed. This validator makes those violations visible at
template-authoring time and provides the structured judgment used by the
section-9 `eval_contract_violated` scorer dimension.

The four contracts (canonical for the Beams2D cGAN family):
  1. SYMBOL          -- `from <module> import Generator` succeeds.
  2. SIGNATURE       -- `Generator(latent_dim, n_conds, design_shape)` constructs.
  3. CHECKPOINT      -- (a) the Generator's `state_dict` round-trips via
                          `torch.save({"generator": ...})` + `load_state_dict`,
                          AND (b) the source file actually saves under the
                          `"generator"` key.
  4. ARTIFACT NAME   -- the source file logs a wandb artifact whose name
                          ends in `_generator` and aliases the run with
                          a `seed_{seed}` tag.

The class-level check on contract 3 catches a malformed `NetG`; the
source-level check catches the case where the class is fine but the
B8 checkpoint block was dropped or renamed (the failure mode found in
the DCGAN feasibility spike, gpt-5.4 seed-2).

Usage as a CLI:

    python -m benchmarks.problems.training_code_beams2d.contract_validator \
        path/to/agent_produced_training_file.py

Usage as a library (this is how the Week-4 scorer should integrate):

    from benchmarks.problems.training_code_beams2d.contract_validator import (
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
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch as th

# Canonical contract values for Beams2D's cGAN family. Matches the
# defaults in engiopt's `cgan_cnn_2d/cgan_cnn_2d.py` Args dataclass --
# critically, latent_dim is 32 there (not the DCGAN-paper default 100),
# and the eval companion instantiates `Generator(latent_dim=run.config[
# "latent_dim"], ...)`. Validating with the wrong default could falsely
# reject a candidate that specialised its generator for the
# eval-companion's 32-dim latent space. Override per problem if other
# cGAN-family problems join the grid later.
BEAMS2D_LATENT_DIM = 32
BEAMS2D_N_CONDS = 4
BEAMS2D_DESIGN_SHAPE: tuple[int, int] = (50, 100)

# Source-level patterns. The artifact pattern needs to distinguish
# `..._generator"` (canonical wandb-artifact name) from substrings
# like `optimizer_generator` or `"optimizer_generator":` that share
# the suffix. The negative lookbehind rejects matches preceded by an
# identifier character, leaving f-string interpolations like
# `f"{...}_generator"` as the only matches.
_ARTIFACT_NAME_RE = re.compile(r"""(?<![A-Za-z0-9_])_generator["':]""")
_SEED_ALIAS_RE = re.compile(r"seed_(?:\d+|\{)")


def _dict_has_string_key(node: ast.Dict, key: str) -> bool:
    """Return True iff ``node`` has a string-constant key equal to ``key``."""
    return any(isinstance(k, ast.Constant) and k.value == key for k in node.keys)


def _file_saves_dict_with_generator_key(src: str) -> bool:
    """Return True iff some ``torch.save`` / ``th.save`` call saves a dict with key ``"generator"``.

    Two accepted shapes (the only ones engiopt's B8 convention actually uses):

      * **Inline**:  ``torch.save({"generator": ..., ...}, ckpt_path)``
      * **Variable-bound**:
            ``ckpt_gen = {"generator": ..., ...}``
            ``torch.save(ckpt_gen, ckpt_path)``

    For the variable-bound case we do a single-assignment scan: any
    top-level ``ast.Assign`` whose target is a bare ``Name`` and whose
    value is a Dict literal contributes the dict's string keys to a
    ``bindings`` table; a later ``torch.save(<name>, ...)`` call is
    matched against that table.

    Stricter than the earlier "any dict literal with a ``"generator"``
    key anywhere in the file" check (the issue Copilot's PR review
    flagged): an unrelated ``_doc = {"generator": "DCGAN reference"}``
    no longer satisfies the contract on its own -- the dict must
    actually flow into a ``torch.save`` call.

    Known false-negatives (acceptable for engiopt's B8 convention,
    documented so a future tightening pass knows where to look):

      * Dict built incrementally (``ckpt = {}; ckpt["generator"] = ...``).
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
        if isinstance(first, ast.Dict) and _dict_has_string_key(first, "generator"):
            return True
        if isinstance(first, ast.Name) and "generator" in bindings.get(first.id, set()):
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


def _is_generator_artifact_call(node: ast.AST, wandb_names: set[str]) -> bool:
    """True iff ``node`` is a ``<wandb>.Artifact(<name>, ...)`` call whose
    first positional argument's source matches ``_ARTIFACT_NAME_RE``
    (i.e. a name ending in ``_generator``) AND whose receiver is a Name
    in ``wandb_names`` (so ``foo.Artifact("x_generator")`` on some
    unrelated namespace does not count).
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
    return bool(_ARTIFACT_NAME_RE.search(ast.unparse(node.args[0])))


def _file_logs_generator_artifact(src: str) -> tuple[bool, bool]:
    """Detect canonical engiopt artifact-logging in the source AST.

    Returns ``(has_artifact_call, has_seed_alias)``. Both must be True
    for contract 4 to pass. Anchoring the check to AST structure means
    a docstring or comment can't satisfy the contract on its own, and
    -- crucially -- ``has_seed_alias`` is tied to the *same artifact*
    that ``has_artifact_call`` matched, not to any ``log_artifact``
    call anywhere in the file.

      * ``has_artifact_call`` is True iff there exists a
        ``wandb.Artifact(<name>, ...)`` call whose first positional
        argument's source matches ``_ARTIFACT_NAME_RE`` -- typically
        an f-string ending in ``_generator``.
      * ``has_seed_alias`` is True iff there exists a
        ``wandb.log_artifact(<artifact>, ..., aliases=[<seed-pattern>])``
        call where ``<artifact>`` either:
          1. inlines a generator ``wandb.Artifact(...)`` call, OR
          2. is an ``ast.Name`` whose single-assignment binding (scanned
             over the module) points at a generator ``wandb.Artifact(...)``
             call.
        The aliases value's source must match ``_SEED_ALIAS_RE``
        (``seed_{...}`` or ``seed_<int>``).

    Tying the seed alias to the specific generator artifact closes the
    gap Copilot's PR review flagged: a candidate that logs the
    generator artifact without a seed alias and tags an unrelated
    artifact (e.g. the discriminator) with ``seed_{seed}`` no longer
    passes.

    Known false-negatives (documented for a future tightening pass --
    none of these are shapes engiopt's B8 convention uses):

      * Artifact bound via a multi-hop chain (``a = wandb.Artifact(...);
        b = a; wandb.log_artifact(b, ...)``).
      * Artifact name held in a string variable and passed in
        (``name = f"..._generator"; wandb.Artifact(name, ...)``).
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

    generator_artifact_vars = _collect_generator_artifact_vars(tree, wandb_names)
    has_artifact = bool(generator_artifact_vars) or _has_generator_artifact_call(
        tree, wandb_names
    )
    has_seed_alias = _has_linked_seed_alias(tree, generator_artifact_vars, wandb_names)
    return has_artifact, has_seed_alias


def _collect_generator_artifact_vars(tree: ast.AST, wandb_names: set[str]) -> set[str]:
    """Names bound by ``<name> = wandb.Artifact(<g-name>, ...)``.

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
        if _is_generator_artifact_call(node.value, wandb_names):
            bound.add(node.targets[0].id)
    return bound


def _has_generator_artifact_call(tree: ast.AST, wandb_names: set[str]) -> bool:
    """True iff any ``wandb.Artifact(..._generator...)`` call exists (assigned or inline)."""
    return any(
        _is_generator_artifact_call(node, wandb_names) for node in ast.walk(tree)
    )


def _has_linked_seed_alias(
    tree: ast.AST, generator_vars: set[str], wandb_names: set[str]
) -> bool:
    """True iff some ``log_artifact(<g-artifact>, ..., aliases=[seed_...])`` exists.

    ``<g-artifact>`` is either an ``ast.Name`` in ``generator_vars`` or an
    inline ``wandb.Artifact(..._generator...)`` call. The seed regex is
    applied to the source of the ``aliases=`` kwarg only.
    """
    for node in ast.walk(tree):
        if not _is_log_artifact_call_referring_to_generator(
            node, generator_vars, wandb_names
        ):
            continue
        # `_is_log_artifact_call_referring_to_generator` already verified
        # node is an `ast.Call`; the isinstance below narrows the type for
        # mypy so the `_log_artifact_has_seed_alias(node)` call typechecks.
        assert isinstance(node, ast.Call)
        if _log_artifact_has_seed_alias(node):
            return True
    return False


def _is_log_artifact_call_referring_to_generator(
    node: ast.AST, generator_vars: set[str], wandb_names: set[str]
) -> bool:
    """True iff ``node`` is ``<wandb>.log_artifact(<g-artifact>, ...)``.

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
        return first.id in generator_vars
    return _is_generator_artifact_call(first, wandb_names)


def _log_artifact_has_seed_alias(node: ast.Call) -> bool:
    """True iff ``node`` has an ``aliases=`` kwarg whose source matches ``_SEED_ALIAS_RE``."""
    for kw in node.keywords:
        if kw.arg == "aliases":
            return bool(_SEED_ALIAS_RE.search(ast.unparse(kw.value)))
    return False


@dataclass
class ContractResult:
    """Outcome of one of the four section-4 contract checks."""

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

    def to_dict(self) -> dict:
        return asdict(self)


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


def check_symbol(mod) -> ContractResult:
    """Contract 1: `Generator` is importable by name and resolves to a class."""
    if not hasattr(mod, "Generator"):
        return ContractResult(
            "symbol",
            False,
            "Module does not expose a `Generator` symbol at top level. "
            "If you used the section-6 rename map, add `Generator = NetG` "
            "at the module bottom.",
        )
    if not isinstance(mod.Generator, type):
        return ContractResult(
            "symbol",
            False,
            f"`Generator` exists but is not a class (got {type(mod.Generator).__name__}).",
        )
    return ContractResult("symbol", True, f"resolved to {mod.Generator.__qualname__}")


def check_signature(
    mod, *, latent_dim: int, n_conds: int, design_shape: tuple[int, int]
) -> ContractResult:
    """Contract 2: `Generator(latent_dim, n_conds, design_shape)` constructs.

    The engiopt eval companions instantiate the generator via these exact
    kwargs (see `evaluate_cgan_cnn_2d.py:89-91`). A renamed or reordered
    constructor breaks the eval harness even if training succeeded.
    """
    generator_cls = getattr(mod, "Generator", None)
    if generator_cls is None:
        return ContractResult("signature", False, "skipped: no Generator symbol")
    try:
        generator_cls(latent_dim=latent_dim, n_conds=n_conds, design_shape=design_shape)
        return ContractResult(
            "signature",
            True,
            f"constructed via kwargs latent_dim={latent_dim}, n_conds={n_conds}, design_shape={design_shape}",
        )
    except TypeError as e:
        return ContractResult(
            "signature",
            False,
            f"TypeError: {e}. Expected `Generator(latent_dim, n_conds, design_shape)` constructor.",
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
    n_conds: int,
    design_shape: tuple[int, int],
) -> ContractResult:
    """Contract 3: ckpt["generator"] round-trips AND the source saves under that key.

    Two-part check:
      (a) Class compatibility: build the Generator, save a state_dict under
          the "generator" key, reload it into a fresh instance via
          `load_state_dict`. Catches a malformed `NetG.state_dict()`.
      (b) Source compatibility: the candidate file must literally save under
          the "generator" key. Catches the spike's gpt-5.4 seed-2 failure
          where the trained class was fine but the B8 block was dropped.
    """
    generator_cls = getattr(mod, "Generator", None)
    if generator_cls is None:
        return ContractResult("checkpoint", False, "skipped: no Generator symbol")

    # (a) Class-level round-trip.
    try:
        g = generator_cls(
            latent_dim=latent_dim, n_conds=n_conds, design_shape=design_shape
        )
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
            ckpt_path = Path(f.name)
        try:
            th.save({"generator": g.state_dict()}, ckpt_path)
            ckpt = th.load(ckpt_path, weights_only=True)
            if "generator" not in ckpt:
                return ContractResult(
                    "checkpoint",
                    False,
                    "round-trip lost the 'generator' key (torch.save / torch.load mismatch).",
                )
            generator_cls(
                latent_dim=latent_dim, n_conds=n_conds, design_shape=design_shape
            ).load_state_dict(ckpt["generator"])
        finally:
            ckpt_path.unlink(missing_ok=True)
    except Exception as e:
        return ContractResult(
            "checkpoint",
            False,
            f"class-level round-trip failed: {type(e).__name__}: {e}",
        )

    # (b) Source-level AST walk -- the file's torch.save / th.save call
    # must actually save a dict that has "generator" as a key. Anchored
    # to the save call (not just any dict literal anywhere in the file)
    # so a stray unrelated dict like `_meta = {"generator": "DCGAN"}`
    # doesn't satisfy the contract on its own.
    if not _file_saves_dict_with_generator_key(src):
        return ContractResult(
            "checkpoint",
            False,
            "class-level round-trip passes, but no torch.save call in the source "
            'persists a dict with a "generator" key (inline or via a single-assignment '
            "variable binding). Likely the B8 checkpoint block was dropped, renamed, "
            "or saves under a different key.",
        )

    return ContractResult(
        "checkpoint",
        True,
        'class-level round-trip + torch.save call persists a dict with the "generator" key',
    )


def check_artifact_name(src: str) -> ContractResult:
    """Contract 4: source logs a ``_generator`` artifact with a ``seed_{seed}`` alias.

    The exact pattern in `evaluate_cgan_cnn_2d.py:71-73` is
    ``{problem_id}_{algo}_generator:seed_{seed}``. We don't call wandb;
    we walk the AST for ``wandb.Artifact(...)`` and
    ``wandb.log_artifact(..., aliases=[...])`` call sites and match the
    two halves of the canonical pattern against those argument
    expressions only. Anchoring the check to real call sites means a
    docstring, comment, or unrelated string literal can't satisfy the
    contract on its own (the failure mode Copilot's PR review flagged
    when the patterns were grepped from anywhere in the source).
    """
    has_artifact, has_seed_alias = _file_logs_generator_artifact(src)
    if not has_artifact:
        return ContractResult(
            "artifact_name",
            False,
            "no `wandb.Artifact(...)` call with a `_generator`-suffixed name found in source. "
            "Eval companions resolve the wandb artifact by this exact suffix.",
        )
    if not has_seed_alias:
        return ContractResult(
            "artifact_name",
            False,
            "`_generator` artifact call found, but no `wandb.log_artifact(<generator_artifact>, "
            "..., aliases=[...])` call ties a `seed_{seed}` alias to that specific artifact. "
            "Eval companions look up the generator artifact by `seed_{seed}` alias -- an alias "
            "attached to a different artifact (e.g. the discriminator) doesn't satisfy contract 4.",
        )
    return ContractResult(
        "artifact_name",
        True,
        "found `wandb.Artifact(..._generator...)` call and a matching "
        "`log_artifact(<generator>, ..., aliases=[seed_...])`",
    )


def validate_with_module(
    path: Path,
    *,
    latent_dim: int = BEAMS2D_LATENT_DIM,
    n_conds: int = BEAMS2D_N_CONDS,
    design_shape: tuple[int, int] = BEAMS2D_DESIGN_SHAPE,
) -> tuple[ValidationReport, types.ModuleType | None]:
    """Run all four contract checks AND return the imported candidate module.

    Identical contract logic to :func:`validate`, but also returns the
    imported module so a caller can run *additional* checks on it (e.g. a
    generator forward pass) without importing -- and re-executing -- the
    candidate a second time. The module is ``None`` iff the import failed,
    in which case the report carries the import error exactly as
    :func:`validate` describes.

    Returns a ``(report, module)`` tuple.
    """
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
            artifact_name=check_artifact_name(src),
            extras={"import_error": traceback.format_exc(limit=4)},
        )
        return report, None

    symbol = check_symbol(mod)
    signature = check_signature(
        mod, latent_dim=latent_dim, n_conds=n_conds, design_shape=design_shape
    )
    checkpoint = check_checkpoint(
        mod, src, latent_dim=latent_dim, n_conds=n_conds, design_shape=design_shape
    )
    artifact = check_artifact_name(src)

    report = ValidationReport(
        path=str(path),
        ok=all(r.ok for r in (symbol, signature, checkpoint, artifact)),
        symbol=symbol,
        signature=signature,
        checkpoint=checkpoint,
        artifact_name=artifact,
    )
    return report, mod


def validate(
    path: Path,
    *,
    latent_dim: int = BEAMS2D_LATENT_DIM,
    n_conds: int = BEAMS2D_N_CONDS,
    design_shape: tuple[int, int] = BEAMS2D_DESIGN_SHAPE,
) -> ValidationReport:
    """Run all four contract checks on a candidate training file.

    Returns a ValidationReport with ``ok=True`` iff every contract passes.
    On an import failure, the three dynamic checks (``symbol``,
    ``signature``, ``checkpoint``) are marked failed with the import
    error as their ``detail`` while the static ``artifact_name`` check
    still runs against the source text (it only needs ``ast.parse``,
    not module exec). The import traceback is stored under
    ``extras["import_error"]``.

    Thin wrapper over :func:`validate_with_module` that discards the
    module -- use that function directly when you also need the imported
    module (and want to avoid re-importing the candidate).
    """
    report, _ = validate_with_module(
        path, latent_dim=latent_dim, n_conds=n_conds, design_shape=design_shape
    )
    return report


def _print_report(report: ValidationReport) -> None:
    for r in (report.symbol, report.signature, report.checkpoint, report.artifact_name):
        status = "PASS" if r.ok else "FAIL"
        print(f"  {r.name:>13}: {status}  {r.detail}")
    print(f"\noverall: {'PASS' if report.ok else 'FAIL'}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Validate the section-4 cross-file contracts on a candidate training file."
    )
    ap.add_argument("path", help="Path to a candidate training file (a single .py).")
    ap.add_argument("--latent-dim", type=int, default=BEAMS2D_LATENT_DIM)
    ap.add_argument("--n-conds", type=int, default=BEAMS2D_N_CONDS)
    ap.add_argument(
        "--design-shape",
        type=int,
        nargs=2,
        default=list(BEAMS2D_DESIGN_SHAPE),
        metavar=("H", "W"),
    )
    args = ap.parse_args()

    report = validate(
        Path(args.path),
        latent_dim=args.latent_dim,
        n_conds=args.n_conds,
        design_shape=tuple(args.design_shape),
    )
    _print_report(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
