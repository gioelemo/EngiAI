"""Problem contracts for engibench design-generation problems.

A single source of truth for the eval-relevant shape facts every
engibench problem exposes (audited against the installed engibench
package):

  * ``problem.design_space.shape`` -- the spatial extent of one design.
    For 2D problems this is ``(H, W)``; 3D ``(D, H, W)``; vector
    problems use a single-tuple ``(N,)``.
  * ``problem.conditions`` -- a dataclass instance whose field count is
    the number of conditioning variables the problem exposes (zero for
    unconditional problems).

This module captures that contract per-problem in :class:`ProblemContract`.
Most of each contract is derivable from the engibench class via
:func:`introspect_engibench_problem`; a small :data:`OVERRIDES` table
fills the fields the heuristics can't determine unambiguously.

One caveat that bites: the DECLARED conditions are not always the width a
generator can take. photonics2d v1 declares six but only three are dataset
columns, the rest being solver settings that do not vary per row. Use the
contract's ``n_conds``, not ``len(problem.conditions_keys)``.

Extensibility
=============
When engibench publishes a new problem class registered in
``engibench.utils.all_problems.BUILTIN_PROBLEMS``, it shows up
automatically in :data:`PROBLEM_MANIFEST` after ``pip install -U
engibench`` -- no benchmark code change required, provided its
``design_space`` is a Gymnasium ``Box`` (the convention every existing
engibench problem follows except :mod:`airfoil`, which uses a composite
``Dict`` space and is skipped pending an OVERRIDE).
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ProblemContract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProblemContract:
    """The eval-relevant shape facts for one engibench problem.

    Three fields suffice for the contract validator's forward-pass
    check: the spatial shape of one design (drives the output-shape
    assertion) and the number of conditions (drives the ``c`` tensor's
    channel count for cgan-family models). The ``problem_id`` is the
    key the rest of the codebase already uses (matches the
    ``BUILTIN_PROBLEMS`` registry key and :class:`ProblemConfig.name`).

    Attributes:
        problem_id: Problem registry key (e.g. ``"beams2d"``).
        design_shape: Shape tuple of one design tensor. For
            ``beams2d`` this is ``(50, 100)``; ``photonics2d`` is
            ``(120, 120)``; ``heatconduction3d`` is ``(51, 51, 51)``;
            ``power_electronics`` is ``(20,)`` (a flat parameter
            vector).
        n_conds: Number of conditioning variables. Zero for
            unconditional problems (``power_electronics``); the count
            of ``conditions`` dataclass fields otherwise.
    """

    problem_id: str
    design_shape: tuple[int, ...]
    n_conds: int

    def __post_init__(self) -> None:
        if not self.problem_id:
            msg = "ProblemContract.problem_id must be non-empty."
            raise ValueError(msg)
        if not self.design_shape:
            msg = f"ProblemContract for {self.problem_id!r}: design_shape is empty."
            raise ValueError(msg)
        if any(not isinstance(d, int) or d <= 0 for d in self.design_shape):
            msg = (
                f"ProblemContract for {self.problem_id!r}: design_shape "
                f"{self.design_shape} must be a tuple of positive ints."
            )
            raise ValueError(msg)
        if self.n_conds < 0:
            msg = (
                f"ProblemContract for {self.problem_id!r}: n_conds "
                f"{self.n_conds} must be >= 0."
            )
            raise ValueError(msg)


# ---------------------------------------------------------------------------
# Introspection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProblemContractOverride:
    """Per-problem overrides for fields auto-introspection can't determine.

    ``design_shape`` auto-derives cleanly for every engibench problem with a
    single ``Box`` design_space, so it is reserved for the ``Dict`` case
    (airfoil) when it joins the grid. ``n_conds`` is overridden where the
    declared conditions are not the width a generator can take -- see the
    photonics2d entry in :data:`OVERRIDES`.
    """

    design_shape: tuple[int, ...] | None = None
    n_conds: int | None = None
    # Reason this override is needed -- shown in errors. Helps future
    # maintainers know whether the override is still required or whether
    # engibench has since cleaned the problem up.
    reason: str = ""


# Manual overrides for engibench problems where pure introspection produces an
# incomplete or wrong contract. Add an entry here if a new problem ships with a
# ``Dict`` design_space, a non-dataclass conditions object, or conditions that
# are not all usable as model input.
OVERRIDES: dict[str, ProblemContractOverride] = {
    # photonics2d v1 declares six conditions but only three are dataset columns.
    # `num_elems_x`, `num_elems_y` and `num_optimization_steps` are solver
    # settings that do not vary per row, so they are not sampled per design and
    # cannot be fed to a generator.
    #
    # Counting all six is what made the photonics2d template unrunnable: it
    # built a six-wide generator and then indexed the dataset by all six keys,
    # raising `ValueError: Column 'num_elems_x' doesn't exist`. Stated here
    # rather than derived because deriving it loads the dataset, and this
    # manifest is built at import.
    #
    # `test_photonics2d_n_conds_matches_engiopt` checks this against
    # `engiopt.transforms.get_scalar_condition_keys`, so it cannot drift
    # silently if engibench changes the problem again.
    "photonics2d": ProblemContractOverride(
        n_conds=3,
        reason=(
            "v1 declares 6 conditions; only lambda1/lambda2/blur_radius are "
            "dataset columns. The other 3 are solver settings, not per-sample "
            "conditions, so a generator cannot take them."
        ),
    ),
}


# Problems that engibench ships (so they appear in ``BUILTIN_PROBLEMS``)
# but which the benchmark intentionally does NOT include yet. These are
# skipped in :func:`_build_manifest`, so ``PROBLEM_MANIFEST`` -- the single
# source of truth every downstream consumer reads (the ``--problem`` CLI
# choices, the contract validator, the SUPPORTED_PAIRS grid) -- stays on
# the established problem set.
#
# ``thermoelastic3d`` landed in engibench but isn't wired into the
# benchmark yet; adopting it is a deliberate follow-up (drop it from this
# set AND extend ``_EXPECTED_VIABLE_PROBLEMS`` in
# ``test_problem_contracts.py``). Note: the problem's module is still
# *imported* by engibench's ``list_problems()`` auto-discovery (its
# top-level ``import napari`` is why ``engibench[all]`` is pinned in
# pyproject.toml); excluding it here only keeps it out of the manifest,
# it does not avoid the import.
_EXCLUDED_PROBLEMS: frozenset[str] = frozenset({"thermoelastic3d"})


def _design_shape_from_space(design_space: Any) -> tuple[int, ...] | None:
    """Return ``design_space.shape`` as a tuple of ints if available.

    Returns ``None`` when the space has no ``shape`` (e.g. Gymnasium's
    ``Dict`` space, which is keyed and has per-key shapes). Such
    problems need an explicit :data:`OVERRIDES` entry naming the
    canonical design field.
    """
    shape = getattr(design_space, "shape", None)
    if shape is None:
        return None
    try:
        return tuple(int(d) for d in shape)
    except (TypeError, ValueError):
        return None


def _n_conds_from_conditions(conditions: Any) -> int:
    """Return the number of fields on ``conditions`` if it's a dataclass.

    Returns ``0`` for problems with no conditions object (unconditional)
    or whose conditions aren't a dataclass instance. The dataclass
    convention is uniform across every currently shipping engibench
    problem.

    Counts the DECLARED conditions, which is not the same as the width a
    generator takes -- see :func:`_n_model_conds`, which is what callers want.
    """
    if conditions is None:
        return 0
    if not dataclasses.is_dataclass(conditions):
        return 0
    return len(dataclasses.fields(conditions))


def _n_model_conds(problem: Any) -> int | None:
    """Width of the condition tensor a generator actually receives, or None.

    A problem's declared conditions are a superset of what can be fed to a model
    as a dense ``(n, n_conds)`` input. photonics2d v1 declares six but only three
    are dataset columns -- ``num_elems_x``, ``num_elems_y`` and
    ``num_optimization_steps`` are solver settings that do not vary per row, so
    they are not in the dataset and cannot be sampled per design. thermoelastic2d
    has the other case: boundary conditions as 65x65 matrices, which cannot be
    stacked alongside scalars.

    Counting declared fields instead is what made the photonics2d template
    unrunnable: it built a six-wide generator and then indexed the dataset by all
    six keys, raising ``ValueError: Column 'num_elems_x' doesn't exist``.

    Returns ``None`` when the dataset cannot be reached (no network, or a problem
    without one), leaving the caller to fall back on the declared count.
    """
    try:
        from engiopt.transforms import (  # noqa: PLC0415  (heavy import)
            get_scalar_condition_keys,
        )

        dataset = problem.dataset["train"]
    except Exception as exc:
        logger.debug("Cannot resolve scalar conditions for the problem: %s", exc)
        return None
    return len(get_scalar_condition_keys(problem, dataset))


def introspect_engibench_problem(problem_id: str) -> ProblemContract:
    """Derive a :class:`ProblemContract` from an engibench problem class.

    Looks the class up in ``engibench.utils.all_problems.BUILTIN_PROBLEMS``
    (engibench's own registry), instantiates it, and reads
    ``design_space.shape`` + ``len(dataclasses.fields(conditions))``.
    Problems whose contract can't be fully derived from those two facts
    need a matching :data:`OVERRIDES` entry.

    Raises:
        ValueError: if the problem_id is not in BUILTIN_PROBLEMS, the
            class fails to instantiate, or the design_space has no
            ``shape`` attribute AND no OVERRIDES entry supplies one.
    """
    from engibench.utils.all_problems import (  # noqa: PLC0415
        BUILTIN_PROBLEMS,
    )

    if problem_id not in BUILTIN_PROBLEMS:
        msg = (
            f"introspect_engibench_problem({problem_id!r}): not found in "
            f"engibench.BUILTIN_PROBLEMS (registered: "
            f"{sorted(BUILTIN_PROBLEMS)})."
        )
        raise ValueError(msg)

    override = OVERRIDES.get(problem_id)
    cls = BUILTIN_PROBLEMS[problem_id]
    try:
        problem = cls()
    except Exception as exc:
        msg = (
            f"introspect_engibench_problem({problem_id!r}): instantiating "
            f"{cls.__qualname__} raised {type(exc).__name__}: {exc}"
        )
        raise ValueError(msg) from exc

    # 1. design_shape -- use a fresh local so mypy can narrow the
    # ``_design_shape_from_space`` Optional separately from the
    # override branch.
    design_shape: tuple[int, ...]
    if override is not None and override.design_shape is not None:
        design_shape = override.design_shape
    else:
        introspected = _design_shape_from_space(getattr(problem, "design_space", None))
        if introspected is None:
            msg = (
                f"introspect_engibench_problem({problem_id!r}): "
                f"design_space has no .shape attribute (likely a Dict or "
                f"Tuple space). Add an OVERRIDES entry with design_shape."
            )
            raise ValueError(msg)
        design_shape = introspected

    # 2. n_conds -- the width a generator takes. Declared conditions are the
    # default; where that is not the usable width, an OVERRIDES entry states it,
    # because deriving it means touching the dataset and this manifest is built
    # eagerly at import (measured: 19s warm, and it would need the network cold).
    # `_n_model_conds` is the authority the override is tested against.
    if override is not None and override.n_conds is not None:
        n_conds = override.n_conds
    else:
        n_conds = _n_conds_from_conditions(getattr(problem, "conditions", None))

    return ProblemContract(
        problem_id=problem_id,
        design_shape=design_shape,
        n_conds=n_conds,
    )


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def _build_manifest() -> dict[str, ProblemContract]:
    """Build ``{problem_id: ProblemContract}`` by introspecting every
    engibench problem in BUILTIN_PROBLEMS.

    Each problem whose introspection fails is logged and skipped -- so a
    single problematic problem doesn't take the whole manifest down.
    Returns an empty dict when engibench (or the all_problems registry)
    can't be imported, mirroring the algorithm-contracts manifest's
    graceful-degradation pattern.
    """
    try:
        from engibench.utils.all_problems import (  # noqa: PLC0415
            BUILTIN_PROBLEMS,
        )
    except ImportError:
        logger.warning(
            "engibench.utils.all_problems is not importable; "
            "PROBLEM_MANIFEST will be empty. Install engibench to use "
            "the problem contracts."
        )
        return {}

    manifest: dict[str, ProblemContract] = {}
    for problem_id in sorted(BUILTIN_PROBLEMS):
        if problem_id in _EXCLUDED_PROBLEMS:
            # Deliberately not part of the benchmark yet -- see
            # :data:`_EXCLUDED_PROBLEMS`.
            continue
        try:
            manifest[problem_id] = introspect_engibench_problem(problem_id)
        except ValueError as exc:
            logger.warning("Skipping engibench problem %r: %s", problem_id, exc)
    return manifest


# Public manifest. Eagerly built at module import (matches the
# established pattern in ``problem_registry.PROBLEMS`` and
# ``algorithm_contracts.ALGORITHM_MANIFEST``), so any introspection
# failure surfaces at import time rather than buried inside a downstream
# call.
PROBLEM_MANIFEST: dict[str, ProblemContract] = _build_manifest()


__all__ = [
    "OVERRIDES",
    "PROBLEM_MANIFEST",
    "ProblemContract",
    "ProblemContractOverride",
    "introspect_engibench_problem",
]
