"""Tests for benchmarks/shared/algorithm_contracts.py.

Three layers:

1. **Pure dataclass tests** (no engiopt required) -- validation rules in
   :class:`AlgorithmContract.__post_init__`, ``artifact_name`` /
   ``checkpoint_filename`` correctness, and the heuristics
   (``_match_class_for_model_type``, ``_infer_family``).

2. **Synthetic-introspection tests** (no engiopt required) -- write a
   tiny fake ``<algo>/<algo>.py`` + ``<algo>/evaluate_<algo>.py`` pair
   into a tmp_path and confirm :func:`introspect_engiopt_algorithm`
   produces the expected contract. This exercises the discovery
   machinery without depending on engiopt's actual source.

3. **Live-manifest tests** (engiopt required, ``pytest.importorskip``ed)
   -- the four deeply-audited algorithms (cgan_cnn_2d, gan_2d,
   diffusion_2d_cond, vqgan) must produce the expected contract values
   when introspected against the real installed engiopt package, and
   :data:`ALGORITHM_MANIFEST` must contain every expected viable
   algorithm.
"""

from __future__ import annotations

import dataclasses
from types import MappingProxyType

import pytest

from benchmarks.shared.agent_contract import AgentContract, AgentContractError
from benchmarks.shared.algorithm_contracts import (
    ALGORITHM_MANIFEST,
    FAMILIES,
    OVERRIDES,
    AlgorithmContract,
    ContractOverride,
    agent_algorithm_contract,
    contract_from_generator,
    resolve_algorithm_contract,
)

# ---------------------------------------------------------------------------
# T6 v2: agent-declared contracts
# ---------------------------------------------------------------------------
_AGENT_BASE = AgentContract(
    family="cvae_flat",
    model_class="CVAE",
    conditioning_layout="flat_2d",
    checkpoint_filename="weights.pt",
    checkpoint_key="net",
    artifact_suffix="model",
    sample_args=("model", "conditions"),
    latent_dim=32,
)


def _agent(**overrides) -> AgentContract:
    return dataclasses.replace(_AGENT_BASE, **overrides)


@pytest.mark.unit
def test_agent_contract_bridge_builds_valid_contract():
    """agent_algorithm_contract maps a novel-family AgentContract to a usable
    AlgorithmContract: agent_declared bypasses the FAMILIES gate, and the artifact
    name / checkpoint filename / key come from the declaration."""
    c = agent_algorithm_contract(_agent(), algo="cgan_cnn_2d")
    assert c.agent_declared is True
    assert c.family == "cvae_flat"  # a family NOT in FAMILIES -- accepted
    assert c.primary_model_type == "model"
    assert c.class_names["model"] == "CVAE"
    # artifact name keyed on the canonical algo + the declared suffix.
    assert c.artifact_name("beams2d", "model") == "beams2d_cgan_cnn_2d_model"
    # checkpoint filename honours the agent's declaration (not `<type>.pth`).
    assert c.checkpoint_filename("model") == "weights.pt"
    assert c.effective_primary_checkpoint_key == "net"


@pytest.mark.unit
def test_agent_declared_bypasses_family_gate_only_when_set():
    """A non-agent contract with an unknown family still fails; agent_declared is
    the only escape hatch."""
    with pytest.raises(ValueError, match="not in FAMILIES"):
        AlgorithmContract(
            algo="x",
            family="cvae_flat",
            model_types=("model",),
            class_names={"model": "CVAE"},
            primary_model_type="model",
        )


@pytest.mark.unit
def test_checkpoint_filename_default_without_override():
    """Without an override the default `<model_type>.pth` convention still holds."""
    c = agent_algorithm_contract(
        _agent(checkpoint_filename="model.pth", artifact_suffix="model"),
        algo="cgan_cnn_2d",
    )
    assert c.checkpoint_filename("model") == "model.pth"


@pytest.mark.unit
def test_conditioning_layout_defaults_to_spatial_4d():
    """A registered / v1 contract keeps the (B, n_conds, 1, 1) cGAN layout -- so the
    canonical functional-eval path is unchanged by the T6 v2 generalisation."""
    c = AlgorithmContract(
        algo="x",
        family="gan",
        model_types=("generator",),
        class_names={"generator": "Generator"},
        primary_model_type="generator",
    )
    assert c.conditioning_layout == "spatial_4d"


@pytest.mark.unit
def test_bad_conditioning_layout_rejected():
    """__post_init__ gates conditioning_layout on CONDITIONING_LAYOUTS."""
    with pytest.raises(ValueError, match="conditioning_layout"):
        AlgorithmContract(
            algo="x",
            family="gan",
            model_types=("generator",),
            class_names={"generator": "Generator"},
            primary_model_type="generator",
            conditioning_layout="spatial_9d",
        )


@pytest.mark.unit
def test_agent_contract_bridge_propagates_conditioning_layout():
    """The bridge carries the agent's DECLARED layout onto the AlgorithmContract, so
    the eval routes conditioning the way the agent's model expects."""
    c = agent_algorithm_contract(
        _agent(conditioning_layout="seq_3d"), algo="cgan_cnn_2d"
    )
    assert c.conditioning_layout == "seq_3d"


@pytest.mark.unit
def test_contract_override_carries_conditioning_layout():
    """The OVERRIDES layout flows through introspection onto the manifest contract.

    Diffusion's UNet cross-attention needs ``seq_3d`` = ``(B, 1, n_conds)``; the
    override expresses it, and introspection defaults everything else to the cGAN
    ``spatial_4d`` layout (so no other algorithm is disturbed).
    """
    assert OVERRIDES["diffusion_2d_cond"].conditioning_layout == "seq_3d"
    assert ALGORITHM_MANIFEST["diffusion_2d_cond"].conditioning_layout == "seq_3d"
    # The default algorithm (no layout override) keeps the cGAN spatial layout.
    assert ALGORITHM_MANIFEST["cgan_cnn_2d"].conditioning_layout == "spatial_4d"
    # No other manifest entry was flipped off the default by this change.
    for algo, contract in ALGORITHM_MANIFEST.items():
        if algo == "diffusion_2d_cond":
            continue
        override = OVERRIDES.get(algo)
        expected = (
            override.conditioning_layout
            if override is not None and override.conditioning_layout is not None
            else "spatial_4d"
        )
        assert contract.conditioning_layout == expected, algo


# ---------------------------------------------------------------------------
# resolve_algorithm_contract: the single resolver shared by eval + validate
# ---------------------------------------------------------------------------
_V2_SOURCE = """
CONTRACT = {
    "family": "cvae_flat", "model_class": "CVAE", "conditioning_layout": "flat_2d",
    "checkpoint_filename": "w.pth", "checkpoint_key": "net", "artifact_suffix": "model",
    "sample_args": ["model", "conditions"], "latent_dim": 8,
}


class CVAE:
    pass
"""


@pytest.mark.unit
def test_resolve_algorithm_contract_prefers_agent_declared():
    """A top-level CONTRACT drives the agent-declared contract, even for a source whose
    `algorithm` id IS registered."""
    c = resolve_algorithm_contract(_V2_SOURCE, algorithm="cgan_cnn_2d")
    assert c is not None and c.agent_declared
    assert c.family == "cvae_flat" and c.conditioning_layout == "flat_2d"


@pytest.mark.unit
def test_resolve_algorithm_contract_falls_back_to_registry():
    """No CONTRACT -> the registered contract for `algorithm`."""
    c = resolve_algorithm_contract(
        "class Generator:\n    pass\n", algorithm="cgan_cnn_2d"
    )
    assert c is not None
    assert c is ALGORITHM_MANIFEST["cgan_cnn_2d"]
    assert not c.agent_declared


@pytest.mark.unit
def test_resolve_algorithm_contract_unknown_algo_is_none():
    """No CONTRACT and an unregistered algorithm -> None."""
    assert resolve_algorithm_contract("x = 1\n", algorithm="not_an_algo") is None


@pytest.mark.unit
def test_resolve_algorithm_contract_malformed_contract_raises():
    """A present-but-malformed CONTRACT raises (distinct from absence)."""
    with pytest.raises(AgentContractError):
        resolve_algorithm_contract(
            "CONTRACT = {'family': 'x'}\n", algorithm="cgan_cnn_2d"
        )


# ---------------------------------------------------------------------------
# Layer 1: dataclass invariants
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestAlgorithmContractValidation:
    """``__post_init__`` rejects malformed contracts and freezes class_names."""

    def test_valid_contract_constructs(self) -> None:
        c = AlgorithmContract(
            algo="x",
            family="gan",
            model_types=("generator", "discriminator"),
            class_names={"generator": "Generator", "discriminator": "Discriminator"},
            primary_model_type="generator",
        )
        assert c.algo == "x"
        assert c.family == "gan"
        assert c.primary_model_type == "generator"

    def test_class_names_is_frozen_mapping(self) -> None:
        c = AlgorithmContract(
            algo="x",
            family="gan",
            model_types=("generator", "discriminator"),
            class_names={"generator": "Generator", "discriminator": "Discriminator"},
            primary_model_type="generator",
        )
        # Frozen via MappingProxyType: still iterable / readable, but
        # cannot be mutated.
        assert isinstance(c.class_names, MappingProxyType)
        with pytest.raises(TypeError):
            c.class_names["generator"] = "Other"  # type: ignore[index]

    def test_unknown_family_rejected(self) -> None:
        with pytest.raises(ValueError, match="family 'rnn' is not in FAMILIES"):
            AlgorithmContract(
                algo="x",
                family="rnn",
                model_types=("model",),
                class_names={"model": "M"},
                primary_model_type="model",
            )

    def test_empty_model_types_rejected(self) -> None:
        with pytest.raises(ValueError, match="model_types is empty"):
            AlgorithmContract(
                algo="x",
                family="gan",
                model_types=(),
                class_names={},
                primary_model_type="generator",
            )

    def test_class_names_keys_must_equal_model_types(self) -> None:
        # Missing key: ``discriminator`` is in model_types but not class_names.
        with pytest.raises(ValueError, match="class_names keys must equal model_types"):
            AlgorithmContract(
                algo="x",
                family="gan",
                model_types=("generator", "discriminator"),
                class_names={"generator": "Generator"},
                primary_model_type="generator",
            )
        # Extra key: ``extra`` is in class_names but not model_types.
        with pytest.raises(ValueError, match="class_names keys must equal model_types"):
            AlgorithmContract(
                algo="x",
                family="gan",
                model_types=("generator",),
                class_names={"generator": "Generator", "extra": "Extra"},
                primary_model_type="generator",
            )

    def test_primary_must_be_in_model_types(self) -> None:
        with pytest.raises(ValueError, match="primary_model_type 'missing' is not in"):
            AlgorithmContract(
                algo="x",
                family="gan",
                model_types=("generator",),
                class_names={"generator": "Generator"},
                primary_model_type="missing",
            )


@pytest.mark.unit
class TestNamingMethods:
    """``artifact_name`` and ``checkpoint_filename`` follow the engiopt format."""

    @pytest.fixture
    def contract(self) -> AlgorithmContract:
        return AlgorithmContract(
            algo="cgan_cnn_2d",
            family="cgan",
            model_types=("generator", "discriminator"),
            class_names={"generator": "Generator", "discriminator": "Discriminator"},
            primary_model_type="generator",
        )

    def test_artifact_name(self, contract: AlgorithmContract) -> None:
        assert (
            contract.artifact_name("beams2d", "generator")
            == "beams2d_cgan_cnn_2d_generator"
        )
        assert (
            contract.artifact_name("beams2d", "discriminator")
            == "beams2d_cgan_cnn_2d_discriminator"
        )

    def test_artifact_name_unknown_model_type_rejected(
        self, contract: AlgorithmContract
    ) -> None:
        with pytest.raises(ValueError, match="Unknown model_type 'transformer'"):
            contract.artifact_name("beams2d", "transformer")

    def test_checkpoint_filename(self, contract: AlgorithmContract) -> None:
        assert contract.checkpoint_filename("generator") == "generator.pth"
        assert contract.checkpoint_filename("discriminator") == "discriminator.pth"

    def test_checkpoint_filename_unknown_model_type_rejected(
        self, contract: AlgorithmContract
    ) -> None:
        with pytest.raises(ValueError, match="Unknown model_type 'foo'"):
            contract.checkpoint_filename("foo")


@pytest.mark.unit
class TestEffectivePrimaryCheckpointKey:
    """``effective_primary_checkpoint_key`` falls back to ``primary_model_type``.

    Pins the two-state contract independently of the cgan_cnn_3d
    integration test in test_contract_validator.py: the property is the
    knob that lets the validator's checkpoint check look up the right
    state_dict key when the engiopt source's key diverges from the wandb
    artifact suffix.
    """

    def test_returns_primary_model_type_when_checkpoint_key_unset(self) -> None:
        c = AlgorithmContract(
            algo="cgan_cnn_2d",
            family="cgan",
            model_types=("generator", "discriminator"),
            class_names={"generator": "Generator", "discriminator": "Discriminator"},
            primary_model_type="generator",
        )
        assert c.primary_checkpoint_key is None
        assert c.effective_primary_checkpoint_key == "generator"

    def test_returns_checkpoint_key_when_set(self) -> None:
        # cgan_cnn_3d's case: state_dict key is "generator" while the
        # primary_model_type (driving the wandb artifact suffix) is
        # "generator_3d".
        c = AlgorithmContract(
            algo="cgan_cnn_3d",
            family="cgan",
            model_types=("generator_3d", "discriminator_3d"),
            class_names={
                "generator_3d": "Generator3D",
                "discriminator_3d": "Discriminator3D",
            },
            primary_model_type="generator_3d",
            primary_checkpoint_key="generator",
        )
        assert c.effective_primary_checkpoint_key == "generator"
        # And the wandb-artifact-driving field is independent.
        assert c.primary_model_type == "generator_3d"


# ---------------------------------------------------------------------------
# Contracts from engiopt's declared facts
# ---------------------------------------------------------------------------
# These replace the tests for the old source-scraping heuristics
# (_discover_model_types, _match_class_for_model_type, _infer_family,
# _pick_primary, introspect_engiopt_algorithm), all removed when EngiOpt PR #75
# made every model declare its own facts. There is nothing left to infer, so
# what is worth testing changed: not "does the guess land on the right answer"
# but "is the declaration carried across faithfully".


class _FakeGenerator:
    """Minimal stand-in for an engiopt ``Generator`` subclass.

    Only the six declared facts are read, so a plain class is enough and the
    tests below need neither engiopt nor a checkpoint.
    """

    algo_id = "fake_gan"
    conditional = True
    design_kinds = ("2d",)
    checkpoint_files: tuple[str, ...] = ("generator.pth",)
    primary_state_key = "generator"
    output_clip = (1e-3, 1.0)
    __module__ = "engiopt.generators.fake_gan.adapter"


@pytest.mark.unit
def test_contract_from_generator_needs_a_family_entry() -> None:
    """An unknown algorithm is refused, not silently given a default family.

    This is what keeps a new upstream generator visible: it surfaces as a named
    skip rather than joining the manifest with a guessed handler.
    """
    with pytest.raises(ValueError, match="no _FAMILY entry"):
        contract_from_generator(_FakeGenerator)


@pytest.mark.unit
def test_contract_from_generator_rejects_empty_checkpoint_files() -> None:
    class _NoFiles(_FakeGenerator):
        algo_id = "cgan_cnn_2d"  # a real family entry, so we reach the files check
        checkpoint_files = ()

    with pytest.raises(ValueError, match="declares no checkpoint_files"):
        contract_from_generator(_NoFiles)


@pytest.mark.unit
def test_cgan_cnn_2d_contract_matches_its_declaration() -> None:
    """The canonical cGAN, and the one the grid actually runs.

    ``model_types`` is ``("generator",)`` rather than the old
    ``("generator", "discriminator")``: ``checkpoint_files`` lists what is needed
    to LOAD the model, and no evaluation ever fetched the discriminator.
    """
    contract = ALGORITHM_MANIFEST["cgan_cnn_2d"]
    assert contract.algo == "cgan_cnn_2d"
    assert contract.family == "cgan"
    assert contract.model_types == ("generator",)
    assert contract.class_names["generator"] == "Generator"
    assert contract.primary_model_type == "generator"
    assert contract.effective_primary_checkpoint_key == "generator"
    assert contract.checkpoint_filename("generator") == "generator.pth"
    assert (
        contract.artifact_name("beams2d", "generator")
        == "beams2d_cgan_cnn_2d_generator"
    )


@pytest.mark.unit
def test_gan_2d_is_the_unconditional_family() -> None:
    """``family`` is ours, not engiopt's: it only picks a family_handlers branch."""
    contract = ALGORITHM_MANIFEST["gan_2d"]
    assert contract.family == "gan"
    assert contract.class_names[contract.primary_model_type] == "Generator"


@pytest.mark.unit
def test_diffusion_class_name_is_not_taken_from_the_adapter() -> None:
    """The checkpointed model is a diffusers UNet, not engiopt's sampler.

    The adapter imports ``DiffusionSampler`` -- a noise-schedule utility, not an
    ``nn.Module`` and not the thing saved -- so deriving the class name from it
    would change what every diffusion prompt asks the agent to define. The
    override stays authoritative.
    """
    contract = ALGORITHM_MANIFEST["diffusion_2d_cond"]
    assert contract.family == "diffusion"
    assert contract.model_types == ("model",)
    assert contract.class_names["model"] == "UNet2DConditionModel"
    assert contract.conditioning_layout == "seq_3d"


@pytest.mark.unit
def test_cgan_cnn_3d_divergence_is_now_declared_not_overridden() -> None:
    """The clearest win: a hand-written override became a stated fact.

    Its checkpoint is ``generator_3d.pth`` while the state dict inside keys on
    ``generator``. That split used to need an OVERRIDE; upstream now declares
    both, and the contract reproduces the old values exactly.
    """
    contract = ALGORITHM_MANIFEST["cgan_cnn_3d"]
    assert contract.model_types == ("generator_3d",)
    assert contract.primary_model_type == "generator_3d"
    assert contract.effective_primary_checkpoint_key == "generator"
    assert contract.checkpoint_filename("generator_3d") == "generator_3d.pth"


@pytest.mark.unit
def test_upstream_wins_where_it_disagrees_with_the_old_guesses() -> None:
    """Two contracts change, because the old inference was simply wrong.

    ``cgan_vae`` saves ``multiview_3d_vaegan.pth``, not the guessed
    ``models.pth``; ``vqgan``'s primary state key is ``transformer``, not the
    guessed ``vqgan``. The class name each candidate must expose is unchanged.
    """
    vae = ALGORITHM_MANIFEST["cgan_vae"]
    assert vae.model_types == ("multiview_3d_vaegan",)
    assert vae.effective_primary_checkpoint_key == "generator"
    assert vae.class_names[vae.primary_model_type] == "Generator3D"

    # vqgan is the counter-case: upstream declares primary_state_key="transformer"
    # and an override deliberately keeps ours at "vqgan". The two mean different
    # things by "primary" -- theirs is which weights to LOAD, ours is which class
    # a candidate exposes and the validator constructs, and VQGANTransformer
    # takes no `device`. Following the declaration there was a TypeError.
    vqgan = ALGORITHM_MANIFEST["vqgan"]
    assert vqgan.primary_model_type == "vqgan"
    assert vqgan.class_names["vqgan"] == "VQGAN"
    assert vqgan.class_names["transformer"] == "VQGANTransformer"


@pytest.mark.unit
def test_cgan_bezier_is_a_named_gap_not_a_silent_one() -> None:
    """engiopt registers 14 generators; we support 13.

    ``cgan_bezier`` gained an adapter in PR #75 (it had no evaluate_*.py before,
    so the old discovery never saw it), but ``family_handlers`` still has no
    branch for it. It must stay out of the manifest AND stay visible.
    """
    all_generators = pytest.importorskip("engiopt.utils.all_generators")
    declared = set(all_generators.BUILTIN_GENERATORS)
    assert declared - set(ALGORITHM_MANIFEST) == {"cgan_bezier"}


# ---------------------------------------------------------------------------
# Manifest tests (live + structural)
# ---------------------------------------------------------------------------


# The 13 algorithms that the installed engiopt package exposes via the
# canonical ``<name>/<name>.py`` + ``<name>/evaluate_<name>.py`` layout.
# ``cgan_bezier`` is excluded because it has no ``evaluate_cgan_bezier.py``;
# ``surrogate_model`` is a sub-package, not a single algorithm; everything
# else with both files is in.
_EXPECTED_VIABLE_ALGOS: frozenset[str] = frozenset(
    {
        "cgan_1d",
        "cgan_2d",
        "cgan_cnn_2d",
        "cgan_cnn_3d",
        "cgan_vae",
        "diffusion_1d",
        "diffusion_2d_cond",
        "gan_1d",
        "gan_2d",
        "gan_bezier",
        "gan_cnn_2d",
        "pixel_cnn_pp_2d",
        "vqgan",
    }
)


@pytest.mark.unit
def test_manifest_contains_all_expected_algorithms() -> None:
    """If this fails on an upgrade, engiopt has added or renamed algos."""
    pytest.importorskip("engiopt")
    assert set(ALGORITHM_MANIFEST.keys()) == _EXPECTED_VIABLE_ALGOS


@pytest.mark.unit
def test_every_manifest_contract_is_self_consistent() -> None:
    """Each contract must pass its own ``__post_init__`` invariants."""
    pytest.importorskip("engiopt")
    for algo, contract in ALGORITHM_MANIFEST.items():
        assert contract.algo == algo
        assert contract.family in FAMILIES
        assert contract.primary_model_type in contract.model_types
        assert set(contract.class_names) == set(contract.model_types)


@pytest.mark.unit
def test_overrides_entries_target_known_algorithms() -> None:
    """Every key in OVERRIDES must be a real engiopt algorithm name.

    If this fails, an override has been stranded (algorithm was renamed or
    removed upstream) and should be cleaned up.
    """
    pytest.importorskip("engiopt")
    stranded = set(OVERRIDES) - _EXPECTED_VIABLE_ALGOS
    assert not stranded, f"OVERRIDES entries with no matching algo: {sorted(stranded)}"


@pytest.mark.unit
class TestContractOverrideDefaults:
    """``ContractOverride`` defaults shouldn't accidentally apply anything."""

    def test_blank_override_is_a_noop(self) -> None:
        ov = ContractOverride()
        assert ov.family is None
        assert ov.model_types is None
        assert ov.class_names is None
        assert ov.primary_model_type is None
        assert ov.reason == ""
