"""Tests for benchmarks/shared/problem_contracts.py.

Three layers (mirroring the algorithm-contracts tests):

1. **Pure dataclass tests** (no engibench required) -- validation
   rules in :class:`ProblemContract.__post_init__` and the small
   helpers (``_design_shape_from_space`` / ``_n_conds_from_conditions``).

2. **Synthetic-introspection tests** (no engibench required) -- patch
   ``BUILTIN_PROBLEMS`` with stub classes and confirm
   :func:`introspect_engibench_problem` produces the expected
   contract. This exercises the discovery + override machinery
   without depending on engibench's actual source.

3. **Live-manifest tests** (engibench required, ``pytest.importorskip``-ed)
   -- the four deeply-audited problems (beams2d, photonics2d,
   heatconduction2d, heatconduction3d) must produce the expected
   contract values when introspected against the real installed
   engibench, and :data:`PROBLEM_MANIFEST` must contain every
   expected viable problem.
"""

from __future__ import annotations

import dataclasses
from typing import ClassVar
from unittest.mock import patch

import pytest

from benchmarks.shared.problem_contracts import (
    _EXCLUDED_PROBLEMS,
    OVERRIDES,
    PROBLEM_MANIFEST,
    ProblemContract,
    ProblemContractOverride,
    _design_shape_from_space,
    _n_conds_from_conditions,
    introspect_engibench_problem,
)

# ---------------------------------------------------------------------------
# Layer 1: dataclass invariants
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestProblemContractValidation:
    """``__post_init__`` rejects malformed contracts."""

    def test_valid_contract_constructs(self) -> None:
        p = ProblemContract(
            problem_id="fake",
            design_shape=(50, 100),
            n_conds=4,
        )
        assert p.problem_id == "fake"
        assert p.design_shape == (50, 100)
        assert p.n_conds == 4

    def test_zero_conditions_allowed(self) -> None:
        # power_electronics is unconditional -- the contract must accept this.
        p = ProblemContract(problem_id="x", design_shape=(20,), n_conds=0)
        assert p.n_conds == 0

    def test_higher_dim_design_shape_allowed(self) -> None:
        # heatconduction3d uses a 3D design tensor.
        p = ProblemContract(problem_id="x", design_shape=(51, 51, 51), n_conds=2)
        assert p.design_shape == (51, 51, 51)

    def test_empty_problem_id_rejected(self) -> None:
        with pytest.raises(ValueError, match="problem_id must be non-empty"):
            ProblemContract(problem_id="", design_shape=(50,), n_conds=0)

    def test_empty_design_shape_rejected(self) -> None:
        with pytest.raises(ValueError, match="design_shape is empty"):
            ProblemContract(problem_id="x", design_shape=(), n_conds=0)

    def test_non_positive_design_shape_rejected(self) -> None:
        with pytest.raises(ValueError, match="must be a tuple of positive ints"):
            ProblemContract(problem_id="x", design_shape=(50, 0), n_conds=4)
        with pytest.raises(ValueError, match="must be a tuple of positive ints"):
            ProblemContract(problem_id="x", design_shape=(-1, 100), n_conds=4)

    def test_negative_n_conds_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"n_conds .* must be >= 0"):
            ProblemContract(problem_id="x", design_shape=(50, 100), n_conds=-1)


# ---------------------------------------------------------------------------
# Layer 1.5: introspection helpers
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDesignShapeFromSpace:
    """``_design_shape_from_space`` reads ``.shape`` from Box-like spaces."""

    def test_returns_shape_from_box_like(self) -> None:
        class FakeBox:
            shape = (50, 100)

        assert _design_shape_from_space(FakeBox()) == (50, 100)

    def test_returns_none_for_dict_space(self) -> None:
        # Gymnasium's Dict space has no top-level .shape; we must skip.
        class FakeDictSpace:
            spaces: ClassVar[dict[str, object]] = {"a": object(), "b": object()}
            # shape attribute deliberately absent

        assert _design_shape_from_space(FakeDictSpace()) is None

    def test_returns_none_for_none(self) -> None:
        assert _design_shape_from_space(None) is None

    def test_returns_none_for_non_iterable_shape(self) -> None:
        class WeirdSpace:
            shape = 123  # not iterable

        assert _design_shape_from_space(WeirdSpace()) is None

    def test_converts_numpy_shape_to_int_tuple(self) -> None:
        # numpy shapes are tuples of numpy ints; need plain Python ints
        # so the dataclass validation passes.
        class NumpyLikeBox:
            shape = (50, 100)  # Python ints suffice for the test

        result = _design_shape_from_space(NumpyLikeBox())
        # Narrow Optional before iterating so pyright doesn't flag the loop.
        assert result is not None
        assert result == (50, 100)
        assert all(isinstance(d, int) for d in result)


@pytest.mark.unit
class TestNCondsFromConditions:
    """``_n_conds_from_conditions`` counts dataclass fields."""

    def test_counts_dataclass_fields(self) -> None:
        @dataclasses.dataclass
        class Conds:
            a: float = 0.0
            b: int = 0
            c: bool = False

        assert _n_conds_from_conditions(Conds()) == 3

    def test_returns_zero_for_none(self) -> None:
        assert _n_conds_from_conditions(None) == 0

    def test_returns_zero_for_non_dataclass(self) -> None:
        # A plain object should be treated as "no conditions" rather
        # than crashing.
        assert _n_conds_from_conditions(object()) == 0


# ---------------------------------------------------------------------------
# Layer 2: synthetic-source introspection (no engibench required)
# ---------------------------------------------------------------------------


class _StubProblem:
    """Minimal stand-in for an engibench problem class for introspection
    tests. Has a Box-like ``design_space`` and a dataclass ``conditions``
    instance.
    """

    @dataclasses.dataclass
    class Conditions:
        a: float = 0.0
        b: float = 0.0

    class _DesignSpace:
        shape = (32, 32)

    def __init__(self) -> None:
        self.design_space = self._DesignSpace()
        self.conditions = self.Conditions()


class _DictSpaceProblem:
    """A problem whose design_space has no ``.shape`` (Dict-like)."""

    class _DictSpace:
        spaces: ClassVar[dict[str, object]] = {"a": object(), "b": object()}
        # shape deliberately absent

    def __init__(self) -> None:
        self.design_space = self._DictSpace()
        self.conditions = None


class _UnconditionalProblem:
    """A problem with no conditions (matches power_electronics)."""

    class _Box:
        shape = (20,)

    def __init__(self) -> None:
        self.design_space = self._Box()
        self.conditions = None


@pytest.mark.unit
class TestIntrospectionOnSyntheticProblem:
    """End-to-end introspection on stub problem classes."""

    def test_stub_problem_introspects_cleanly(self) -> None:
        with patch(
            "engibench.utils.all_problems.BUILTIN_PROBLEMS",
            {"stub": _StubProblem},
        ):
            contract = introspect_engibench_problem("stub")
        assert contract.problem_id == "stub"
        assert contract.design_shape == (32, 32)
        assert contract.n_conds == 2

    def test_unknown_problem_id_raises(self) -> None:
        with patch(
            "engibench.utils.all_problems.BUILTIN_PROBLEMS",
            {"stub": _StubProblem},
        ):
            with pytest.raises(ValueError, match="not found in"):
                introspect_engibench_problem("missing")

    def test_dict_design_space_raises_with_actionable_message(self) -> None:
        with patch(
            "engibench.utils.all_problems.BUILTIN_PROBLEMS",
            {"weird": _DictSpaceProblem},
        ):
            with pytest.raises(ValueError, match="OVERRIDES entry with design_shape"):
                introspect_engibench_problem("weird")

    def test_unconditional_problem_introspects_with_zero_conds(self) -> None:
        with patch(
            "engibench.utils.all_problems.BUILTIN_PROBLEMS",
            {"uncond": _UnconditionalProblem},
        ):
            contract = introspect_engibench_problem("uncond")
        assert contract.design_shape == (20,)
        assert contract.n_conds == 0

    def test_override_supplies_design_shape_when_introspection_fails(self) -> None:
        """An OVERRIDES entry can rescue a Dict-design-space problem."""
        override = ProblemContractOverride(
            design_shape=(2, 192),
            reason="composite Dict space; canonical design lives at .spaces['coords']",
        )
        with (
            patch(
                "engibench.utils.all_problems.BUILTIN_PROBLEMS",
                {"weird": _DictSpaceProblem},
            ),
            patch.dict(OVERRIDES, {"weird": override}, clear=False),
        ):
            contract = introspect_engibench_problem("weird")
        assert contract.design_shape == (2, 192)
        # n_conds still zero because the stub has no conditions and the
        # override didn't supply one.
        assert contract.n_conds == 0

    def test_override_takes_precedence_over_introspection(self) -> None:
        """When both auto-introspection AND the override produce a value,
        the override wins. Lets us patch upstream changes in engibench
        without waiting for a release.
        """
        override = ProblemContractOverride(design_shape=(64, 64), n_conds=7)
        with (
            patch(
                "engibench.utils.all_problems.BUILTIN_PROBLEMS",
                {"stub": _StubProblem},
            ),
            patch.dict(OVERRIDES, {"stub": override}, clear=False),
        ):
            contract = introspect_engibench_problem("stub")
        assert contract.design_shape == (64, 64)  # override, not the stub's (32, 32)
        assert contract.n_conds == 7  # override, not the stub's 2


# ---------------------------------------------------------------------------
# Layer 3: live introspection against installed engibench
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _engibench_available() -> None:
    pytest.importorskip("engibench.utils.all_problems")


@pytest.mark.unit
def test_introspect_beams2d(_engibench_available: None) -> None:
    """beams2d: the canonical 2D conditional problem (cgan_cnn_2d's target)."""
    contract = introspect_engibench_problem("beams2d")
    assert contract.problem_id == "beams2d"
    assert contract.design_shape == (50, 100)
    assert contract.n_conds == 4  # volfrac, rmin, forcedist, overhang_constraint


@pytest.mark.unit
def test_introspect_photonics2d(_engibench_available: None) -> None:
    """photonics2d: different spatial shape AND different n_conds from beams2d."""
    contract = introspect_engibench_problem("photonics2d")
    assert contract.design_shape == (120, 120)
    # v1 declares six conditions but only three are usable as model input:
    # alongside lambda1/lambda2/blur_radius it surfaces num_elems_x, num_elems_y
    # and num_optimization_steps, which are solver settings that do not vary per
    # row and are therefore not dataset columns at all.
    #
    # This assertion previously read 6, on the reasoning that n_conds "has to
    # match what the problem actually reports". That was the bug: a six-wide
    # generator was built and the dataset then indexed by all six keys, raising
    # `ValueError: Column 'num_elems_x' doesn't exist` -- so photonics2d training
    # could never run. n_conds is the width a MODEL takes, which is the scalar
    # conditions present in the dataset. Pinned by an OVERRIDES entry and checked
    # against engiopt in test_photonics2d_n_conds_matches_engiopt.
    assert contract.n_conds == 3


@pytest.mark.unit
def test_introspect_heatconduction2d(_engibench_available: None) -> None:
    """heatconduction2d: another 2D problem with a 2-field Conditions."""
    contract = introspect_engibench_problem("heatconduction2d")
    assert contract.design_shape == (101, 101)
    assert contract.n_conds == 2


@pytest.mark.unit
def test_introspect_heatconduction3d(_engibench_available: None) -> None:
    """heatconduction3d: proves 3D shapes flow through cleanly."""
    contract = introspect_engibench_problem("heatconduction3d")
    assert contract.design_shape == (51, 51, 51)
    assert contract.n_conds == 2


# ---------------------------------------------------------------------------
# Manifest tests (live + structural)
# ---------------------------------------------------------------------------


# The 8 engibench problems with a single-Box ``design_space`` --
# auto-derivable today. ``airfoil`` is excluded because its design_space
# is a ``Dict`` and needs an OVERRIDE that names which Box to use as
# the canonical design.
#
# ``beams3d`` and ``mto2d`` arrived with the 217394232 engibench pin. Being
# in the manifest does NOT make them benchmark problems: the ``--problem``
# choices come from ``problem_registry.PROBLEMS``, while the manifest only
# feeds the contract validator. That is the same reason heatconduction2d/3d
# and power_electronics sit here without being benchmarked.
_EXPECTED_VIABLE_PROBLEMS: frozenset[str] = frozenset(
    {
        "beams2d",
        "beams3d",
        "heatconduction2d",
        "heatconduction3d",
        "mto2d",
        "photonics2d",
        "power_electronics",
        "thermoelastic2d",
    }
)


@pytest.mark.unit
def test_manifest_contains_all_expected_problems(_engibench_available: None) -> None:
    """If this fails on an upgrade, engibench has added or renamed problems
    OR airfoil's design_space changed to a single Box.

    Note: problems engibench ships but that the benchmark intentionally
    defers live in :data:`_EXCLUDED_PROBLEMS`, not here -- see
    :func:`test_excluded_problems_are_discovered_but_kept_out_of_manifest`.
    """
    assert set(PROBLEM_MANIFEST.keys()) == _EXPECTED_VIABLE_PROBLEMS


@pytest.mark.unit
def test_excluded_problems_are_discovered_but_kept_out_of_manifest(
    _engibench_available: None,
) -> None:
    """``_EXCLUDED_PROBLEMS`` are deliberately deferred: engibench *discovers*
    them (they're in ``BUILTIN_PROBLEMS``) but ``_build_manifest`` skips them,
    so they never reach ``PROBLEM_MANIFEST`` or any downstream consumer.

    Pins the intentional exclusion so it can't silently regress: if the
    denylist is dropped, an excluded problem leaks into the manifest and
    ``test_manifest_contains_all_expected_problems`` flips red; if engibench
    stops shipping an excluded problem (or its discovery dep goes missing),
    the first assertion here flags the stale denylist entry.

    Concretely today: ``thermoelastic3d`` ships in engibench but is not yet
    wired into the benchmark (its module's top-level ``import napari`` is why
    ``engibench[all]`` is pinned). It must be discoverable but excluded.
    """
    from engibench.utils.all_problems import BUILTIN_PROBLEMS

    assert _EXCLUDED_PROBLEMS, "expected at least one deferred problem"
    for problem_id in _EXCLUDED_PROBLEMS:
        assert problem_id in BUILTIN_PROBLEMS, (
            f"{problem_id!r} is in _EXCLUDED_PROBLEMS but engibench no longer "
            "ships it -- drop the stale denylist entry."
        )
        assert problem_id not in PROBLEM_MANIFEST, (
            f"{problem_id!r} leaked into PROBLEM_MANIFEST despite the denylist."
        )
    # The two sets must be disjoint by construction.
    assert _EXCLUDED_PROBLEMS.isdisjoint(PROBLEM_MANIFEST)


@pytest.mark.unit
def test_every_manifest_contract_is_self_consistent(
    _engibench_available: None,
) -> None:
    """Each contract must pass its own ``__post_init__`` invariants."""
    for problem_id, contract in PROBLEM_MANIFEST.items():
        assert contract.problem_id == problem_id
        assert contract.design_shape  # non-empty
        assert all(d > 0 for d in contract.design_shape)
        assert contract.n_conds >= 0


@pytest.mark.unit
def test_overrides_entries_target_known_problems(_engibench_available: None) -> None:
    """Every key in OVERRIDES must be a real engibench problem name.

    If this fails, an override has been stranded (problem was renamed or
    removed upstream) and should be cleaned up.
    """
    from engibench.utils.all_problems import BUILTIN_PROBLEMS

    stranded = set(OVERRIDES) - set(BUILTIN_PROBLEMS)
    assert not stranded, (
        f"OVERRIDES entries with no matching problem: {sorted(stranded)}"
    )


@pytest.mark.unit
class TestProblemContractOverrideDefaults:
    """``ProblemContractOverride`` defaults shouldn't accidentally apply anything."""

    def test_blank_override_is_a_noop(self) -> None:
        ov = ProblemContractOverride()
        assert ov.design_shape is None
        assert ov.n_conds is None
        assert ov.reason == ""


@pytest.mark.slow
def test_photonics2d_n_conds_matches_engiopt() -> None:
    """The photonics2d n_conds override must match what engiopt would feed a model.

    The override exists because deriving this loads the dataset and
    PROBLEM_MANIFEST is built at import (19s warm, and it needs the network
    cold). That trade buys speed at the cost of a hard-coded number, so this is
    the test that keeps the number honest: marked slow because it pays exactly
    the dataset cost the override avoids.

    If engibench changes photonics2d's conditions again, this fails here rather
    than as a `Column '...' doesn't exist` deep inside a training run.
    """
    engiopt_transforms = pytest.importorskip("engiopt.transforms")
    all_problems = pytest.importorskip("engibench.utils.all_problems")

    problem = all_problems.BUILTIN_PROBLEMS["photonics2d"]()
    problem.reset(seed=1)
    scalar_keys = engiopt_transforms.get_scalar_condition_keys(
        problem, problem.dataset["train"]
    )

    assert PROBLEM_MANIFEST["photonics2d"].n_conds == len(scalar_keys), (
        f"photonics2d override says n_conds="
        f"{PROBLEM_MANIFEST['photonics2d'].n_conds} but engiopt would feed "
        f"{len(scalar_keys)} conditions {scalar_keys}. Update the OVERRIDES entry."
    )
    # ml_gan_inference takes the first n_conds of conditions_keys as the model's
    # inputs, to avoid this dataset load; that is only right while engiopt's
    # scalar keys are that prefix.
    from src.tools.engiopt import _model_condition_keys

    problem.problem_id = "photonics2d"
    assert _model_condition_keys(problem) == scalar_keys


@pytest.mark.slow
@pytest.mark.parametrize("problem_id", ["beams2d", "photonics2d"])
def test_template_condition_order_matches_engiopt(problem_id: str) -> None:
    """The templates and engiopt must put the conditions in the same order.

    The templates train on ``problem.conditions_keys`` filtered to the dataset
    columns, in declared order. The evaluators rebuild the condition tensor with
    ``get_scalar_condition_keys`` -- the staged package has no metadata.json to
    say otherwise. The count test above cannot see a reordering, and nothing
    else would fail: a generator fed its conditions in the wrong slots just
    scores a worse MMD.
    """
    engiopt_transforms = pytest.importorskip("engiopt.transforms")
    all_problems = pytest.importorskip("engibench.utils.all_problems")

    problem = all_problems.BUILTIN_PROBLEMS[problem_id]()
    problem.reset(seed=1)
    template_order = [
        key
        for key in problem.conditions_keys
        if key in problem.dataset["train"].column_names
    ]

    for split in ("train", "test"):
        engiopt_order = list(
            engiopt_transforms.get_scalar_condition_keys(
                problem, problem.dataset[split]
            )
        )
        assert engiopt_order == template_order, (
            f"{problem_id} {split}: engiopt orders the conditions {engiopt_order} "
            f"but the templates train on {template_order}."
        )
