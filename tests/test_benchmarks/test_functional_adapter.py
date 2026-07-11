"""Tests for benchmarks/shared/functional_adapter.py.

The runtime adapter between the harness and an agent's declared model interface:
conditioning routing (``route_conditions``), sample-arg binding (``bind_sample_args``
+ ``harness_bindings``), and the model-build dispatch (``build_model_from_contract``).
Shared by the eval path (src/tools/functional_eval.py) and the validate path
(benchmarks/shared/contract_validator.py), so it is tested here in isolation.
"""

from __future__ import annotations

import pytest
import torch as th

from benchmarks.shared import functional_adapter as fa


@pytest.mark.unit
def test_route_conditions_layouts():
    """Each declared layout reshapes raw (B, n_conds) to the model's expected shape."""
    raw = th.zeros(3, 4)  # (B=3, n_conds=4)
    assert tuple(fa.route_conditions(raw, "spatial_4d").shape) == (3, 4, 1, 1)
    assert tuple(fa.route_conditions(raw, "flat_2d").shape) == (3, 4)
    assert tuple(fa.route_conditions(raw, "seq_3d").shape) == (3, 1, 4)
    assert tuple(fa.route_conditions(raw, "none").shape) == (3, 4)  # unchanged


@pytest.mark.unit
def test_route_conditions_robust_to_spatial_input():
    """Routing keys off total element count, so a spatial (B, n, 1, 1) input routes the
    same as a flat (B, n) input -- v1's mock feeds 4d, real sampling feeds 2d."""
    spatial = th.zeros(3, 4, 1, 1)
    assert tuple(fa.route_conditions(spatial, "flat_2d").shape) == (3, 4)
    assert tuple(fa.route_conditions(spatial, "spatial_4d").shape) == (3, 4, 1, 1)


@pytest.mark.unit
def test_route_conditions_unknown_layout_raises():
    with pytest.raises(fa.AgentInterfaceError, match="conditioning_layout"):
        fa.route_conditions(th.zeros(2, 4), "spatial_9d")


@pytest.mark.unit
def test_bind_sample_args_binds_subset_and_reorder():
    """Binds by name, so a reordered subset of the harness values works."""

    def s(design_shape, model, conditions):  # noqa: ARG001  -- signature probe
        return None

    avail = fa.harness_bindings(
        "M", "C", n_samples=5, latent_dim=8, design_shape=(2, 2), device="cpu"
    )
    bound = fa.bind_sample_args(s, avail)
    assert bound == {"design_shape": (2, 2), "model": "M", "conditions": "C"}


@pytest.mark.unit
def test_bind_sample_args_conditions_tensor_alias():
    """Both the `conditions` and canonical `conditions_tensor` spellings bind."""

    def s(model, conditions_tensor):  # noqa: ARG001  -- signature probe
        return None

    bound = fa.bind_sample_args(
        s, {"model": "M", "conditions": "C", "conditions_tensor": "C"}
    )
    assert bound == {"model": "M", "conditions_tensor": "C"}


@pytest.mark.unit
def test_bind_sample_args_unbindable_param_raises():
    """A required param the harness has no value for fails loudly, not with a cryptic
    TypeError at call time."""

    def s(model, mystery):  # noqa: ARG001  -- signature probe
        return None

    with pytest.raises(fa.AgentInterfaceError, match="cannot bind"):
        fa.bind_sample_args(s, {"model": "M"})


@pytest.mark.unit
def test_bind_sample_args_default_param_tolerated():
    """An unknown param WITH a default is left to its default (not an error)."""

    def s(model, temperature=1.0):  # noqa: ARG001  -- signature probe
        return None

    assert fa.bind_sample_args(s, {"model": "M"}) == {"model": "M"}


@pytest.mark.unit
def test_bind_sample_args_varargs_skipped():
    """*args / **kwargs absorb nothing the harness must supply."""

    def s(model, *args, **kwargs):  # noqa: ARG001  -- signature probe
        return None

    assert fa.bind_sample_args(s, {"model": "M", "device": "cpu"}) == {"model": "M"}


@pytest.mark.unit
def test_bind_sample_args_positional_only_raises():
    """A positional-only param (via `/`) can't be keyword-bound; the adapter rejects it
    with a clear message instead of a cryptic TypeError at sampler(**bound) time."""

    def s(model, /, conditions):  # noqa: ARG001  -- signature probe
        return None

    with pytest.raises(fa.AgentInterfaceError, match="positional-only"):
        fa.bind_sample_args(s, {"model": "M", "conditions": "C"})


@pytest.mark.unit
def test_harness_bindings_keys_match_sample_bindings():
    """DRIFT GUARD: the eval-time bindable names must equal the set the parser
    validates declared sample_args against, or the two layers disagree."""
    from benchmarks.shared.agent_contract import SAMPLE_BINDINGS

    b = fa.harness_bindings(
        "m", "c", n_samples=1, latent_dim=1, design_shape=(1, 1), device="cpu"
    )
    assert set(b) == set(SAMPLE_BINDINGS)


# ---------------------------------------------------------------------------
# build_model_from_contract: the agent-vs-registry build dispatch
# ---------------------------------------------------------------------------


def _problem():
    from benchmarks.shared.problem_contracts import ProblemContract

    return ProblemContract(problem_id="beams2d", design_shape=(5, 6), n_conds=4)


@pytest.mark.unit
def test_build_model_from_contract_agent_uses_positional_constructor():
    """An agent-declared contract builds via the standardized positional constructor
    (latent_dim, n_conds, design_shape), bypassing construct_model."""
    from benchmarks.shared.agent_contract import AgentContract
    from benchmarks.shared.algorithm_contracts import agent_algorithm_contract

    seen = {}

    class Probe:
        def __init__(self, latent_dim, n_conds, design_shape):
            seen["args"] = (latent_dim, n_conds, design_shape)

    agent = AgentContract(
        family="cvae_flat",
        model_class="Probe",
        conditioning_layout="flat_2d",
        checkpoint_filename="w.pth",
        checkpoint_key="net",
        artifact_suffix="model",
        sample_args=("model", "conditions"),
        latent_dim=8,
    )
    contract = agent_algorithm_contract(agent, algo="cgan_cnn_2d")
    model = fa.build_model_from_contract(
        Probe, latent_dim=8, problem=_problem(), contract=contract
    )
    assert isinstance(model, Probe)
    assert seen["args"] == (8, 4, (5, 6))  # (latent_dim, n_conds, design_shape)


@pytest.mark.unit
def test_build_model_from_contract_registry_delegates_to_construct_model(monkeypatch):
    """A registered (non-agent) contract routes through the family-aware construct_model
    with the family kwargs -- not the positional agent constructor."""
    from benchmarks.shared.algorithm_contracts import AlgorithmContract

    sentinel = object()
    seen = {}

    def fake_construct(model_cls, *, latent_dim, problem, family):  # noqa: ARG001
        seen.update(latent_dim=latent_dim, family=family, problem=problem)
        return sentinel

    monkeypatch.setattr(
        "benchmarks.shared.family_handlers.construct_model", fake_construct
    )
    contract = AlgorithmContract(
        algo="cgan_cnn_2d",
        family="cgan",
        model_types=("generator",),
        class_names={"generator": "Generator"},
        primary_model_type="generator",
    )
    out = fa.build_model_from_contract(
        object, latent_dim=8, problem=_problem(), contract=contract
    )
    assert out is sentinel
    assert seen["family"] == "cgan" and seen["latent_dim"] == 8
