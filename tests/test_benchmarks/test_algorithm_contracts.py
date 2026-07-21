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
from pathlib import Path
from types import MappingProxyType

import pytest

from benchmarks.shared.agent_contract import AgentContract, AgentContractError
from benchmarks.shared.algorithm_contracts import (
    ALGORITHM_MANIFEST,
    FAMILIES,
    OVERRIDES,
    AlgorithmContract,
    ContractOverride,
    _discover_model_types,
    _infer_family,
    _match_class_for_model_type,
    _pick_primary,
    agent_algorithm_contract,
    introspect_engiopt_algorithm,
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
# Heuristic tests (no engiopt required)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMatchClassHeuristic:
    """``_match_class_for_model_type`` picks the right class or returns None."""

    def test_exact_capitalize_match(self) -> None:
        # `str.capitalize` -> first letter upper, rest lower. Matches when
        # the candidate has the same shape (``generator`` -> ``Generator``).
        assert (
            _match_class_for_model_type("generator", ["Generator", "Other"])
            == "Generator"
        )

    def test_unique_substring_match(self) -> None:
        # ``vqgan`` (lowercase) is a substring of ``VQGAN`` (case-insensitive)
        # and not of ``Encoder`` -> unique match.
        assert _match_class_for_model_type("vqgan", ["VQGAN", "Encoder"]) == "VQGAN"

    def test_multi_substring_match_returns_none(self) -> None:
        # ``vqgan`` matches both ``VQGAN`` and ``VQGANTransformer`` -> ambiguous.
        assert (
            _match_class_for_model_type("vqgan", ["VQGAN", "VQGANTransformer"]) is None
        )

    def test_no_match_returns_none(self) -> None:
        assert _match_class_for_model_type("model", ["Encoder", "Decoder"]) is None


@pytest.mark.unit
class TestInferFamilyHeuristic:
    """``_infer_family`` maps model_types + algo to a family or None."""

    def test_cgan_family_from_generator_discriminator_and_prefix(self) -> None:
        assert _infer_family(("generator", "discriminator"), "cgan_cnn_2d") == "cgan"

    def test_gan_family_from_generator_discriminator_no_cgan_prefix(self) -> None:
        assert _infer_family(("generator", "discriminator"), "gan_2d") == "gan"

    def test_cgan_3d_suffix_form(self) -> None:
        assert (
            _infer_family(("generator_3d", "discriminator_3d"), "cgan_cnn_3d") == "cgan"
        )

    def test_vqgan_family_from_model_types(self) -> None:
        assert (
            _infer_family(("cvqgan", "vqgan", "discriminator", "transformer"), "vqgan")
            == "vqgan"
        )

    def test_diffusion_family(self) -> None:
        assert _infer_family(("model",), "diffusion_2d_cond") == "diffusion"

    def test_pixelcnn_family(self) -> None:
        assert _infer_family(("model",), "pixel_cnn_pp_2d") == "pixelcnn"

    def test_unrecognised_returns_none(self) -> None:
        assert _infer_family(("model",), "novel_algo") is None


@pytest.mark.unit
class TestPickPrimary:
    """``_pick_primary`` chooses which model_type's wandb artifact is the
    one ``evaluate_model`` downloads. Several branches here are pure
    defensive code -- no engiopt algorithm currently flows through them at
    introspection time (the OVERRIDES set ``primary_model_type`` explicitly
    for the edge cases), so direct unit tests are the only verification.
    """

    def test_prefers_generator_when_present(self) -> None:
        # GAN / cGAN: ``generator`` wins the preferred list.
        assert _pick_primary(("generator", "discriminator")) == "generator"

    def test_prefers_model_when_no_generator(self) -> None:
        # Diffusion / PixelCNN: ``model`` is the only entry.
        assert _pick_primary(("model",)) == "model"

    def test_prefers_vqgan_when_no_generator_or_model(self) -> None:
        # VQGAN-style: neither ``generator`` nor ``model`` present, ``vqgan``
        # wins. (NOT exercised at runtime today -- vqgan OVERRIDE sets
        # primary_model_type explicitly -- but kept as defensive logic.)
        assert (
            _pick_primary(("cvqgan", "vqgan", "discriminator", "transformer"))
            == "vqgan"
        )

    def test_generator_prefix_fallback(self) -> None:
        # cgan_cnn_3d-style ``_3d`` suffix: no exact ``generator`` but a
        # ``generator_*`` entry exists. The prefix-startswith loop picks the
        # first such match. (Also defensive: cgan_cnn_3d's OVERRIDE sets
        # primary_model_type explicitly -- only future suffixed algos
        # without overrides would hit this path.)
        assert _pick_primary(("generator_3d", "discriminator_3d")) == "generator_3d"

    def test_final_fallback_returns_first_listed(self) -> None:
        # Nothing matches any preference -- falls through to model_types[0].
        assert _pick_primary(("foo", "bar")) == "foo"


@pytest.mark.unit
class TestDiscoverModelTypes:
    """``_discover_model_types`` parses ``wandb.Artifact(...)`` calls."""

    def test_single_artifact(self) -> None:
        src = 'wandb.Artifact(f"{args.problem_id}_{args.algo}_generator", type="model")'
        assert _discover_model_types(src) == ("generator",)

    def test_preserves_first_seen_order(self) -> None:
        # Deterministic order matters: it ends up in AlgorithmContract.model_types,
        # which downstream code iterates for things like checkpoint paths.
        src = (
            'wandb.Artifact(f"{args.problem_id}_{args.algo}_a", type="model")\n'
            'wandb.Artifact(f"{args.problem_id}_{args.algo}_b", type="model")\n'
            'wandb.Artifact(f"{args.problem_id}_{args.algo}_c", type="model")\n'
        )
        assert _discover_model_types(src) == ("a", "b", "c")

    def test_dedupes_repeat_calls(self) -> None:
        # Some training files emit the same artifact more than once (periodic
        # save inside the loop). Dedup keeps the first occurrence.
        src = (
            'wandb.Artifact(f"{args.problem_id}_{args.algo}_generator", type="model")\n'
            'wandb.Artifact(f"{args.problem_id}_{args.algo}_discriminator", type="model")\n'
            'wandb.Artifact(f"{args.problem_id}_{args.algo}_generator", type="model")\n'
        )
        assert _discover_model_types(src) == ("generator", "discriminator")

    def test_no_artifact_calls_returns_empty(self) -> None:
        assert _discover_model_types("# no wandb.Artifact calls in here\n") == ()


# ---------------------------------------------------------------------------
# Layer 2: synthetic-source introspection (no engiopt required)
# ---------------------------------------------------------------------------


def _write_fake_algo(base: Path, algo: str, training_src: str, eval_src: str) -> Path:
    """Lay out a fake engiopt-style algorithm directory at ``base/algo``."""
    algo_dir = base / algo
    algo_dir.mkdir()
    (algo_dir / f"{algo}.py").write_text(training_src, encoding="utf-8")
    (algo_dir / f"evaluate_{algo}.py").write_text(eval_src, encoding="utf-8")
    return algo_dir


_GAN_TRAINING_SRC = """\
import wandb
import torch.nn as nn

class Generator(nn.Module):
    def forward(self, z):
        return z

class Discriminator(nn.Module):
    def forward(self, x):
        return x

if __name__ == "__main__":
    artifact_gen = wandb.Artifact(f"{args.problem_id}_{args.algo}_generator", type="model")
    artifact_disc = wandb.Artifact(f"{args.problem_id}_{args.algo}_discriminator", type="model")
"""

_GAN_EVAL_SRC = """\
from engiopt.fake_gan.fake_gan import Generator
from engiopt import metrics
"""


@pytest.mark.unit
class TestIntrospectionOnSyntheticAlgo:
    """End-to-end introspection on a fake source tree."""

    def test_synthetic_gan_introspects_cleanly(self, tmp_path: Path) -> None:
        algo_dir = _write_fake_algo(
            tmp_path, "fake_gan", _GAN_TRAINING_SRC, _GAN_EVAL_SRC
        )
        contract = introspect_engiopt_algorithm(algo_dir)
        assert contract.algo == "fake_gan"
        assert contract.family == "gan"
        assert contract.model_types == ("generator", "discriminator")
        assert dict(contract.class_names) == {
            "generator": "Generator",
            "discriminator": "Discriminator",
        }
        assert contract.primary_model_type == "generator"

    def test_missing_wandb_artifact_raises(self, tmp_path: Path) -> None:
        algo_dir = _write_fake_algo(
            tmp_path,
            "no_artifact",
            "# no wandb.Artifact calls here\n",
            "from engiopt.no_artifact.no_artifact import Generator\n",
        )
        with pytest.raises(ValueError, match=r"no `wandb\.Artifact"):
            introspect_engiopt_algorithm(algo_dir)

    def test_unresolvable_class_names_raises(self, tmp_path: Path) -> None:
        # Training file has the artifact line but no matching class
        # definition or eval import.
        training = (
            "import wandb\n"
            'if __name__ == "__main__":\n'
            '    wandb.Artifact(f"{args.problem_id}_{args.algo}_model", type="model")\n'
        )
        eval_src = "# no engiopt imports\n"
        algo_dir = _write_fake_algo(tmp_path, "novel_algo", training, eval_src)
        with pytest.raises(ValueError, match="could not resolve class_names"):
            introspect_engiopt_algorithm(algo_dir)

    def test_override_supplies_missing_pieces(self, tmp_path: Path) -> None:
        """``OVERRIDES`` can fill in fields introspection can't determine."""
        training = (
            "import wandb\n"
            'if __name__ == "__main__":\n'
            '    wandb.Artifact(f"{args.problem_id}_{args.algo}_model", type="model")\n'
        )
        eval_src = "# nothing imported\n"
        algo_dir = _write_fake_algo(tmp_path, "diffusion_2d_cond", training, eval_src)
        # diffusion_2d_cond is in OVERRIDES -- the override supplies the
        # ``UNet2DConditionModel`` class name and forces the
        # ``diffusion`` family. The class is imported from the external
        # ``diffusers`` library, so introspection alone can't find it.
        contract = introspect_engiopt_algorithm(algo_dir)
        assert contract.family == "diffusion"
        assert contract.class_names["model"] == "UNet2DConditionModel"
        assert contract.model_types == ("model",)
        assert contract.primary_model_type == "model"

    def test_override_takes_precedence_over_introspection(self, tmp_path: Path) -> None:
        """Override values beat what introspection would pick up.

        Use ``diffusion_2d_cond`` where the training file *does* define a
        plain ``class Model(nn.Module):`` -- introspection alone would
        resolve ``model -> Model``, but the override forces
        ``UNet2DConditionModel`` (the actual trained model, imported
        from the ``diffusers`` library).
        """
        training = (
            "import wandb\n"
            "import torch.nn as nn\n"
            "class Model(nn.Module):\n"
            "    pass\n"
            'if __name__ == "__main__":\n'
            '    wandb.Artifact(f"{args.problem_id}_{args.algo}_model", type="model")\n'
        )
        eval_src = "from engiopt.diffusion_2d_cond.diffusion_2d_cond import Model\n"
        algo_dir = _write_fake_algo(tmp_path, "diffusion_2d_cond", training, eval_src)
        contract = introspect_engiopt_algorithm(algo_dir)
        assert contract.class_names["model"] == "UNet2DConditionModel"


# ---------------------------------------------------------------------------
# Layer 3: live introspection against installed engiopt
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def engiopt_root() -> Path:
    engiopt = pytest.importorskip("engiopt")
    if engiopt.__file__ is None:  # pragma: no cover - namespace package edge
        pytest.skip("engiopt has no __file__")
    return Path(engiopt.__file__).parent


@pytest.mark.unit
def test_introspect_cgan_cnn_2d(engiopt_root: Path) -> None:
    """The canonical cGAN: capitalize match + eval imports + family inference."""
    contract = introspect_engiopt_algorithm(engiopt_root / "cgan_cnn_2d")
    assert contract.algo == "cgan_cnn_2d"
    assert contract.family == "cgan"
    assert contract.model_types == ("generator", "discriminator")
    assert dict(contract.class_names) == {
        "generator": "Generator",
        "discriminator": "Discriminator",
    }
    assert contract.primary_model_type == "generator"
    assert (
        contract.artifact_name("beams2d", "generator")
        == "beams2d_cgan_cnn_2d_generator"
    )
    assert contract.checkpoint_filename("generator") == "generator.pth"


@pytest.mark.unit
def test_introspect_gan_2d(engiopt_root: Path) -> None:
    """Unconditional GAN -- proves the family inference distinguishes cgan vs gan."""
    contract = introspect_engiopt_algorithm(engiopt_root / "gan_2d")
    assert contract.algo == "gan_2d"
    assert contract.family == "gan"
    assert contract.model_types == ("generator", "discriminator")
    assert dict(contract.class_names) == {
        "generator": "Generator",
        "discriminator": "Discriminator",
    }


@pytest.mark.unit
def test_introspect_diffusion_2d_cond(engiopt_root: Path) -> None:
    """Diffusion needs OVERRIDES: the trained model is ``UNet2DConditionModel``
    imported from the ``diffusers`` library, not engiopt's own
    ``DiffusionSampler`` (which is a noise-schedule utility, not an
    ``nn.Module``). Introspection would land on DiffusionSampler --
    the wrong target, since the wandb artifact + state_dict belong to
    the UNet -- so the OVERRIDE pins ``"UNet2DConditionModel"``.
    """
    contract = introspect_engiopt_algorithm(engiopt_root / "diffusion_2d_cond")
    assert contract.family == "diffusion"
    assert contract.model_types == ("model",)
    assert contract.class_names["model"] == "UNet2DConditionModel"
    assert contract.primary_model_type == "model"


@pytest.mark.unit
def test_introspect_vqgan(engiopt_root: Path) -> None:
    """VQGAN: 4 model_types, multi-class override (cvqgan/vqgan share VQGAN)."""
    contract = introspect_engiopt_algorithm(engiopt_root / "vqgan")
    assert contract.family == "vqgan"
    assert contract.model_types == ("cvqgan", "vqgan", "discriminator", "transformer")
    assert contract.class_names["cvqgan"] == "VQGAN"
    assert contract.class_names["vqgan"] == "VQGAN"
    assert contract.class_names["discriminator"] == "Discriminator"
    assert contract.class_names["transformer"] == "VQGANTransformer"
    assert contract.primary_model_type == "vqgan"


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
