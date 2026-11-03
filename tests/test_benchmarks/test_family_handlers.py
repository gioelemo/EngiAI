"""Tests for benchmarks/shared/family_handlers.py.

Three layers:

1. **Pure handler tests** (no engiopt / engibench instantiation) --
   construct / forward / family_check semantics on synthetic
   ``nn.Module`` candidates that match (or violate) each handler's
   shape assumptions.

2. **Dispatcher tests** -- ``get_handler`` picks the right concrete
   handler for the (family, _cnn_-substring) combination, and raises
   :class:`NotImplementedError` for the combos PR 5+ will add.

3. **Live integration tests** (engiopt + engibench required,
   ``pytest.importorskip``ed) -- the canonical
   ``engiopt/cgan_cnn_2d/cgan_cnn_2d.py`` keeps passing under
   ``CGanCnnHandler`` (no behavioural drift from PR 2's hand-coded
   logic), and ``engiopt/gan_2d/gan_2d.py`` passes under
   ``GanMlpHandler`` (PR 4's new client).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch as th
from torch import nn

from benchmarks.shared.algorithm_contracts import AlgorithmContract
from benchmarks.shared.family_handlers import (
    _BEZIER_N_CONTROL_POINTS,
    _BEZIER_N_DATA_POINTS,
    _BEZIER_NOISE_DIM,
    _PIXELCNN_NR_LOGISTIC_MIX,
    _UNET1D_CHANNELS,
    CGanCnnHandler,
    CGanMlpHandler,
    Diffusion1dHandler,
    DiffusionHandler,
    FamilyHandler,
    GanBezierHandler,
    GanCnnHandler,
    GanMlpHandler,
    PixelCnnHandler,
    VaeHandler,
    VqganHandler,
    _center_crop_to_design_shape,
    _DummyNormalizer,
    _is_cnn_algorithm,
    _make_dummy_normalizer,
    _signature_takes,
    construct_model,
    get_handler,
)
from benchmarks.shared.problem_contracts import ProblemContract

# Canonical beams2d problem contract used by every cgan_cnn_2d test in
# this file (don't pull from PROBLEM_MANIFEST so the unit tests stay
# engibench-independent at this layer).
_BEAMS2D = ProblemContract(problem_id="beams2d", design_shape=(50, 100), n_conds=4)
# A small heatconduction3d-flavoured contract used by the 3D Conv toy
# generators below. The shape is intentionally tiny ((8, 8, 8) instead
# of the real (51, 51, 51)) so the toy ``ConvTranspose3d`` kernel sizes
# stay manageable -- the integration test against the real engiopt
# source uses ``PROBLEM_MANIFEST["heatconduction3d"]``.
_HEATCONDUCTION3D_SMALL = ProblemContract(
    problem_id="heatconduction3d", design_shape=(8, 8, 8), n_conds=2
)


# ---------------------------------------------------------------------------
# Layer 1a: CGanCnnHandler
# ---------------------------------------------------------------------------


class _ToyCGanCnnGenerator(nn.Module):
    """Minimal cGAN-CNN-shaped Generator: spatial z, conditional, Conv layer."""

    def __init__(self, latent_dim: int, n_conds: int, design_shape: tuple[int, ...]):
        super().__init__()
        self.design_shape = design_shape
        # Single ConvTranspose2d that maps (B, L+N, 1, 1) -> (B, 1, H, W)
        h, w = design_shape
        self.deconv = nn.ConvTranspose2d(latent_dim + n_conds, 1, kernel_size=(h, w))

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        return self.deconv(th.cat([z, c], dim=1))


class _ToyMlpGenerator(nn.Module):
    """Minimal MLP-shaped Generator wrongly fed to the CNN handler."""

    def __init__(self, latent_dim: int, n_conds: int, design_shape: tuple[int, ...]):
        super().__init__()
        h, w = design_shape
        self.lin = nn.Linear(latent_dim + n_conds, h * w)

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        return self.lin(th.cat([z, c], dim=1))


@pytest.mark.unit
class TestCGanCnnHandler:
    """Construct + forward + family_check on cgan_cnn-shaped candidates."""

    def test_construct_passes_n_conds_kwarg(self) -> None:
        handler = CGanCnnHandler()
        model = handler.construct(_ToyCGanCnnGenerator, latent_dim=32, problem=_BEAMS2D)
        assert isinstance(model, _ToyCGanCnnGenerator)

    def test_forward_uses_spatial_2d_z_for_2d_problem(self) -> None:
        handler = CGanCnnHandler()
        model = handler.construct(_ToyCGanCnnGenerator, latent_dim=32, problem=_BEAMS2D)
        model.eval()
        out = handler.forward(model, batch_size=2, latent_dim=32, problem=_BEAMS2D)
        # Conv with kernel_size=design_shape over (B, L+N, 1, 1) yields
        # (B, 1, H, W) -- the canonical cgan_cnn output shape.
        assert out.shape == (2, 1, 50, 100)

    def test_forward_uses_spatial_3d_z_for_3d_problem(self) -> None:
        """3D problems get z = (B, L, 1, 1, 1) -- the trailing-ones rank
        scales with ``problem.design_shape``'s ndim.
        """

        class _Toy3D(nn.Module):
            def __init__(
                self,
                latent_dim: int,
                n_conds: int,
                design_shape: tuple[int, ...],
            ):
                super().__init__()
                d, h, w = design_shape
                self.deconv = nn.ConvTranspose3d(
                    latent_dim + n_conds, 1, kernel_size=(d, h, w)
                )

            def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
                return self.deconv(th.cat([z, c], dim=1))

        handler = CGanCnnHandler()
        model = handler.construct(
            _Toy3D, latent_dim=16, problem=_HEATCONDUCTION3D_SMALL
        )
        model.eval()
        out = handler.forward(
            model, batch_size=2, latent_dim=16, problem=_HEATCONDUCTION3D_SMALL
        )
        assert out.shape == (2, 1, 8, 8, 8)

    def test_family_check_passes_on_conv_generator(self) -> None:
        handler = CGanCnnHandler()
        model = _ToyCGanCnnGenerator(32, 4, (50, 100))
        ok, detail, extras = handler.family_check(model)
        assert ok is True
        assert "ConvTranspose2d" in extras["conv_layers"]
        assert "conv layer" in detail

    def test_family_check_fails_on_pure_mlp(self) -> None:
        handler = CGanCnnHandler()
        model = _ToyMlpGenerator(32, 4, (50, 100))
        ok, detail, extras = handler.family_check(model)
        assert ok is False
        assert extras["conv_layers"] == []
        assert "Conv*" in detail or "MLP" in detail


# ---------------------------------------------------------------------------
# Layer 1b: GanMlpHandler
# ---------------------------------------------------------------------------


class _ToyGanMlpGenerator(nn.Module):
    """Minimal gan_2d-shaped Generator: flat z, NO conditions, Linear."""

    def __init__(self, latent_dim: int, design_shape: tuple[int, ...]):
        super().__init__()
        h, w = design_shape
        self.lin = nn.Linear(latent_dim, h * w)

    def forward(self, z: th.Tensor) -> th.Tensor:
        return self.lin(z)


class _ToyCnnUnconditionalGenerator(nn.Module):
    """Conv generator that would crash on flat (B, L) input -- wrong family."""

    def __init__(self, latent_dim: int, design_shape: tuple[int, ...]):
        super().__init__()
        h, w = design_shape
        self.deconv = nn.ConvTranspose2d(latent_dim, 1, kernel_size=(h, w))

    def forward(self, z: th.Tensor) -> th.Tensor:
        return self.deconv(z)


@pytest.mark.unit
class TestGanMlpHandler:
    """Construct + forward + family_check on gan_mlp-shaped candidates."""

    def test_construct_no_n_conds_kwarg(self) -> None:
        """The MLP-GAN constructor signature is ``(latent_dim, design_shape)``.

        Guards against a regression where the dispatcher accidentally
        passes n_conds to a non-conditional model (TypeError on
        ``unexpected keyword argument``).
        """
        handler = GanMlpHandler()
        model = handler.construct(_ToyGanMlpGenerator, latent_dim=32, problem=_BEAMS2D)
        assert isinstance(model, _ToyGanMlpGenerator)

    def test_forward_uses_flat_z_no_conditions(self) -> None:
        handler = GanMlpHandler()
        model = handler.construct(_ToyGanMlpGenerator, latent_dim=32, problem=_BEAMS2D)
        model.eval()
        out = handler.forward(model, batch_size=2, latent_dim=32, problem=_BEAMS2D)
        # MLP yields (B, prod(design_shape)) -- flat, not spatial.
        assert out.shape == (2, 50 * 100)

    def test_forward_on_wrong_family_model_crashes(self) -> None:
        """A CNN generator wrongly routed here would receive flat z and crash.

        Confirms the handler's input shape is the differentiating
        signal: a CNN model expecting ``(B, L, 1, 1)`` blows up on
        ``(B, L)``. (At runtime the dispatcher prevents this via the
        ``_cnn_`` substring check; the test pins the behaviour so a
        future routing bug doesn't pass silently.)
        """
        handler = GanMlpHandler()
        # Construct the CNN-style generator with the MLP signature
        # (latent_dim, design_shape) since that's what GanMlpHandler.construct
        # passes. The forward() call then feeds flat z, which crashes.
        model = handler.construct(
            _ToyCnnUnconditionalGenerator, latent_dim=32, problem=_BEAMS2D
        )
        model.eval()
        with pytest.raises(RuntimeError):
            handler.forward(model, batch_size=2, latent_dim=32, problem=_BEAMS2D)

    def test_family_check_passes_on_mlp(self) -> None:
        handler = GanMlpHandler()
        model = _ToyGanMlpGenerator(32, (50, 100))
        ok, detail, extras = handler.family_check(model)
        assert ok is True
        assert "Linear" in extras["linear_layers"]
        assert "MLP" in detail or "Linear" in detail

    def test_family_check_fails_on_pure_conv(self) -> None:
        handler = GanMlpHandler()
        model = _ToyCnnUnconditionalGenerator(32, (50, 100))
        ok, _detail, extras = handler.family_check(model)
        assert ok is False
        assert extras["linear_layers"] == []


# ---------------------------------------------------------------------------
# Layer 1c: CGanMlpHandler  (PR 7b)
# ---------------------------------------------------------------------------


class _ToyCGanMlpGenerator(nn.Module):
    """Minimal cgan_2d-shaped Generator: flat z + flat c, MLP, conditional."""

    def __init__(self, latent_dim: int, n_conds: int, design_shape: tuple[int, ...]):
        super().__init__()
        h, w = design_shape
        self.lin = nn.Linear(latent_dim + n_conds, h * w)

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        return self.lin(th.cat([z, c], dim=1))


@pytest.mark.unit
class TestCGanMlpHandler:
    """Construct + forward + family_check on cgan_mlp-shaped candidates."""

    def test_construct_passes_n_conds_kwarg(self) -> None:
        """The conditional-MLP constructor signature is
        ``(latent_dim, n_conds, design_shape)`` -- same as CGanCnn.
        Guards against a regression where the cgan branch stops
        threading ``n_conds`` for non-CNN variants.
        """
        handler = CGanMlpHandler()
        model = handler.construct(_ToyCGanMlpGenerator, latent_dim=32, problem=_BEAMS2D)
        assert isinstance(model, _ToyCGanMlpGenerator)

    def test_forward_uses_flat_z_and_flat_c(self) -> None:
        handler = CGanMlpHandler()
        model = handler.construct(_ToyCGanMlpGenerator, latent_dim=32, problem=_BEAMS2D)
        model.eval()
        out = handler.forward(model, batch_size=2, latent_dim=32, problem=_BEAMS2D)
        # MLP yields (B, prod(design_shape)) -- flat, not spatial.
        assert out.shape == (2, 50 * 100)

    def test_forward_on_wrong_family_model_crashes(self) -> None:
        """A CNN cgan generator wrongly routed here receives flat z + c
        and crashes -- pins the dispatcher's ``_cnn_`` substring check
        as the differentiating signal between CGanCnn and CGanMlp.
        """
        handler = CGanMlpHandler()
        model = handler.construct(_ToyCGanCnnGenerator, latent_dim=32, problem=_BEAMS2D)
        model.eval()
        with pytest.raises(RuntimeError):
            handler.forward(model, batch_size=2, latent_dim=32, problem=_BEAMS2D)

    def test_family_check_passes_on_mlp(self) -> None:
        handler = CGanMlpHandler()
        model = _ToyCGanMlpGenerator(32, 4, (50, 100))
        ok, detail, extras = handler.family_check(model)
        assert ok is True
        assert "Linear" in extras["linear_layers"]
        assert "MLP" in detail or "Linear" in detail

    def test_family_check_fails_on_pure_conv(self) -> None:
        handler = CGanMlpHandler()
        model = _ToyCGanCnnGenerator(32, 4, (50, 100))
        ok, _detail, extras = handler.family_check(model)
        assert ok is False
        assert extras["linear_layers"] == []


# ---------------------------------------------------------------------------
# Layer 1d: GanCnnHandler  (PR 7b)
# ---------------------------------------------------------------------------


class _ToyGanCnnGenerator(nn.Module):
    """Minimal gan_cnn_2d-shaped Generator: spatial z, NO conditions, Conv."""

    def __init__(self, latent_dim: int, design_shape: tuple[int, ...]):
        super().__init__()
        h, w = design_shape
        self.deconv = nn.ConvTranspose2d(latent_dim, 1, kernel_size=(h, w))

    def forward(self, z: th.Tensor) -> th.Tensor:
        return self.deconv(z)


@pytest.mark.unit
class TestGanCnnHandler:
    """Construct + forward + family_check on gan_cnn-shaped candidates."""

    def test_construct_no_n_conds_kwarg(self) -> None:
        """The unconditional-CNN GAN constructor signature is
        ``(latent_dim, design_shape)`` -- same as GanMlp. Guards
        against a regression where the gan branch starts threading
        ``n_conds`` for CNN variants (TypeError on unexpected kwarg).
        """
        handler = GanCnnHandler()
        model = handler.construct(_ToyGanCnnGenerator, latent_dim=32, problem=_BEAMS2D)
        assert isinstance(model, _ToyGanCnnGenerator)

    def test_forward_uses_spatial_2d_z_no_conditions(self) -> None:
        handler = GanCnnHandler()
        model = handler.construct(_ToyGanCnnGenerator, latent_dim=32, problem=_BEAMS2D)
        model.eval()
        out = handler.forward(model, batch_size=2, latent_dim=32, problem=_BEAMS2D)
        # Conv with kernel_size=design_shape over (B, L, 1, 1) yields
        # (B, 1, H, W) -- the canonical gan_cnn output shape.
        assert out.shape == (2, 1, 50, 100)

    def test_forward_on_wrong_family_model_crashes(self) -> None:
        """An MLP generator wrongly routed here receives spatial z
        ``(B, L, 1, 1)`` and crashes on the Linear matmul -- pins the
        dispatcher's ``_cnn_`` substring check as the differentiating
        signal between GanMlp and GanCnn.
        """
        handler = GanCnnHandler()
        model = handler.construct(_ToyGanMlpGenerator, latent_dim=32, problem=_BEAMS2D)
        model.eval()
        with pytest.raises(RuntimeError):
            handler.forward(model, batch_size=2, latent_dim=32, problem=_BEAMS2D)

    def test_family_check_passes_on_conv_generator(self) -> None:
        handler = GanCnnHandler()
        model = _ToyGanCnnGenerator(32, (50, 100))
        ok, detail, extras = handler.family_check(model)
        assert ok is True
        assert "ConvTranspose2d" in extras["conv_layers"]
        assert "conv layer" in detail

    def test_family_check_fails_on_pure_mlp(self) -> None:
        handler = GanCnnHandler()
        model = _ToyGanMlpGenerator(32, (50, 100))
        ok, detail, extras = handler.family_check(model)
        assert ok is False
        assert extras["conv_layers"] == []
        assert "Conv*" in detail or "MLP" in detail


# ---------------------------------------------------------------------------
# Layer 2: dispatcher
# ---------------------------------------------------------------------------


def _contract(algo: str, family: str) -> AlgorithmContract:
    return AlgorithmContract(
        algo=algo,
        family=family,
        model_types=("generator", "discriminator"),
        class_names={"generator": "Generator", "discriminator": "Discriminator"},
        primary_model_type="generator",
    )


@pytest.mark.unit
class TestIsCnnAlgorithm:
    """``_is_cnn_algorithm`` recognises the ``_cnn_`` engiopt convention."""

    @pytest.mark.parametrize(
        ("algo", "expected"),
        [
            ("cgan_cnn_2d", True),
            ("cgan_cnn_3d", True),
            ("gan_cnn_2d", True),
            ("gan_2d", False),
            ("cgan_2d", False),
            ("gan_bezier", False),
            ("diffusion_2d_cond", False),
        ],
    )
    def test_recognises_engiopt_convention(self, algo: str, expected: bool) -> None:
        assert _is_cnn_algorithm(algo) is expected


@pytest.mark.unit
class TestGetHandler:
    """``get_handler`` dispatches by family + ``_cnn_`` substring."""

    def test_cgan_cnn_2d_routes_to_cgan_cnn_handler(self) -> None:
        h = get_handler(_contract("cgan_cnn_2d", "cgan"))
        assert isinstance(h, CGanCnnHandler)

    def test_cgan_cnn_3d_routes_to_cgan_cnn_handler(self) -> None:
        # Same handler is reused for 3D -- the trailing-ones forward shape
        # scales with problem.design_shape.
        h = get_handler(_contract("cgan_cnn_3d", "cgan"))
        assert isinstance(h, CGanCnnHandler)

    def test_gan_2d_routes_to_gan_mlp_handler(self) -> None:
        h = get_handler(_contract("gan_2d", "gan"))
        assert isinstance(h, GanMlpHandler)

    def test_gan_1d_routes_to_gan_mlp_handler(self) -> None:
        # Same handler for 1D / bezier -- they're MLP gans too.
        h = get_handler(_contract("gan_1d", "gan"))
        assert isinstance(h, GanMlpHandler)

    def test_diffusion_2d_cond_routes_to_diffusion_handler(self) -> None:
        # PR 5 ships DiffusionHandler for the diffusers UNet variant
        # (``UNet2DConditionModel``). The dispatcher narrows by algo
        # name (not just by family) because diffusion has two
        # incompatible architectures behind the same family label --
        # the Unet1D variant gets its own Diffusion1dHandler in PR 8.
        h = get_handler(_contract("diffusion_2d_cond", "diffusion"))
        assert isinstance(h, DiffusionHandler)

    def test_vqgan_routes_to_vqgan_handler(self) -> None:
        # PR 6: VQGAN has one algorithm today (``vqgan``); the dispatcher
        # routes by family alone (no CNN/MLP variant).
        h = get_handler(_contract("vqgan", "vqgan"))
        assert isinstance(h, VqganHandler)

    def test_diffusion_1d_does_not_misroute_to_diffusion_handler(self) -> None:
        """diffusion_1d uses Unet1D from ``denoising_diffusion_pytorch`` --
        a different library with a different constructor signature
        than the ``diffusers`` UNet :class:`DiffusionHandler` is built
        for. Even though PR 8 adds :class:`Diffusion1dHandler`, the
        dispatcher MUST NOT route diffusion_1d to DiffusionHandler;
        the kwarg mismatch would produce a confusing TypeError instead
        of cleanly running diffusion_1d's own handler. Pins the
        narrowing so a future refactor can't silently regress.
        """
        h = get_handler(_contract("diffusion_1d", "diffusion"))
        assert not isinstance(h, DiffusionHandler)
        assert isinstance(h, Diffusion1dHandler)

    def test_cgan_2d_routes_to_cgan_mlp_handler(self) -> None:
        # PR 7b: conditional MLP -- same construct signature as
        # CGanCnnHandler (n_conds passed) but a different forward shape
        # (flat z + flat c, no spatial trailing-ones).
        h = get_handler(_contract("cgan_2d", "cgan"))
        assert isinstance(h, CGanMlpHandler)

    def test_gan_cnn_2d_routes_to_gan_cnn_handler(self) -> None:
        # PR 7b: unconditional CNN -- same construct signature as
        # GanMlpHandler (no n_conds) but a different forward shape
        # (spatial z, no c).
        h = get_handler(_contract("gan_cnn_2d", "gan"))
        assert isinstance(h, GanCnnHandler)

    def test_cgan_vae_routes_to_vae_handler(self) -> None:
        # PR 7c: VAE family has one algorithm today (cgan_vae); the
        # dispatcher routes by family alone. The handler delegates
        # construct to construct_model("vae"), which shares the cgan
        # branch because "vae" is a member of CONDITIONAL_FAMILIES.
        h = get_handler(_contract("cgan_vae", "vae"))
        assert isinstance(h, VaeHandler)

    def test_gan_bezier_routes_to_gan_bezier_handler(self) -> None:
        # PR 7e: gan_bezier is gan-family but has a fundamentally
        # different shape than gan_2d / gan_cnn_2d / gan_1d (no
        # design_shape, 6-tuple forward). The dispatcher narrows by
        # algorithm NAME -- same pattern diffusion_2d_cond uses --
        # claiming its slot before the GanMlpHandler fallback for
        # generic gan-family algos.
        h = get_handler(_contract("gan_bezier", "gan"))
        assert isinstance(h, GanBezierHandler)

    def test_pixel_cnn_pp_2d_routes_to_pixel_cnn_handler(self) -> None:
        # PR 8: pixelcnn family has one algorithm today; the dispatcher
        # routes by family alone (no CNN/MLP variant for autoregressive
        # models).
        h = get_handler(_contract("pixel_cnn_pp_2d", "pixelcnn"))
        assert isinstance(h, PixelCnnHandler)

    def test_diffusion_1d_routes_to_diffusion_1d_handler(self) -> None:
        # PR 8: diffusion family now has TWO handlers behind it. The
        # dispatcher narrows by algorithm name (diffusion_1d ->
        # Diffusion1dHandler, diffusion_2d_cond -> DiffusionHandler) --
        # same pattern construct_model uses internally to dispatch
        # between Unet1D and UNet2DConditionModel.
        h = get_handler(_contract("diffusion_1d", "diffusion"))
        assert isinstance(h, Diffusion1dHandler)

    def test_gan_bezier_under_wrong_family_falls_through(self) -> None:
        """Pins the ``family == "gan"`` guard on the gan_bezier
        dispatch (PR 7e review fix): an algorithm named ``gan_bezier``
        misclassified under a family that ISN'T already claimed by
        an earlier branch (cgan / gan / vqgan / vae / diffusion) must
        NOT silently land in :class:`GanBezierHandler` -- it should
        fall through to :class:`NotImplementedError`. We use
        ``"surrogate"`` (a placeholder family for "anything we
        haven't shipped a handler for yet"); the test fails if the
        guard regresses to a bare ``contract.algo == "gan_bezier"``.

        (``family="cgan"`` would NOT exercise the guard -- the cgan
        branches at the top of the dispatcher consume the contract
        before the gan_bezier line is even reached, landing in
        :class:`CGanMlpHandler`. That's correct dispatcher behaviour
        but tests a different invariant.)
        """
        with pytest.raises(NotImplementedError, match="No FamilyHandler"):
            get_handler(_contract("gan_bezier", "surrogate"))

    def test_unknown_family_raises_with_actionable_message(self) -> None:
        """Sanity guard: every engiopt algorithm in the manifest today
        has a handler (PR 8 ships the last two). The
        NotImplementedError fallback still has to fire for genuinely
        unknown contracts -- e.g. an OVERRIDES entry typo that names
        a family no branch handles. Uses the placeholder
        ``"surrogate"`` family for "anything we haven't shipped a
        handler for yet".
        """
        with pytest.raises(NotImplementedError, match="No FamilyHandler"):
            get_handler(_contract("hypothetical_algo", "surrogate"))


@pytest.mark.unit
class TestFamilyHandlerProtocol:
    """The abstract base can't be instantiated directly."""

    def test_abstract_base_cannot_instantiate(self) -> None:
        with pytest.raises(TypeError, match="abstract"):
            FamilyHandler()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# Layer 3: live engiopt integration
#
# The ``cgan_cnn_2d_path`` and ``gan_2d_path`` fixtures live in
# ``tests/test_benchmarks/conftest.py`` -- pytest auto-discovers them
# from any test under this directory.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_cgan_cnn_2d_real_source_passes_under_cgan_cnn_handler(
    cgan_cnn_2d_path: Path,
) -> None:
    """The canonical cgan_cnn_2d source builds + runs + family-checks cleanly.

    Validates PR 4 is behaviour-preserving on the existing client: the
    real engiopt cgan_cnn_2d Generator passes every CGanCnnHandler
    check under the beams2d problem contract.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST
    from benchmarks.shared.contract_validator import (
        _import_candidate,
    )

    mod = _import_candidate(cgan_cnn_2d_path)
    contract = ALGORITHM_MANIFEST["cgan_cnn_2d"]
    handler = get_handler(contract)
    assert isinstance(handler, CGanCnnHandler)

    cls = getattr(mod, contract.class_names[contract.primary_model_type])
    model = handler.construct(cls, latent_dim=32, problem=_BEAMS2D)
    model.eval()

    family_ok, _, _ = handler.family_check(model)
    assert family_ok

    out = handler.forward(model, batch_size=2, latent_dim=32, problem=_BEAMS2D)
    assert out.numel() == 2 * 50 * 100


@pytest.mark.unit
def test_gan_2d_real_source_passes_under_gan_mlp_handler(
    gan_2d_path: Path,
) -> None:
    """The canonical gan_2d source builds + runs + family-checks cleanly.

    The headline test of PR 4: the second engiopt algorithm (a
    fundamentally different shape than cgan_cnn_2d -- MLP, no n_conds,
    flat z, single-arg forward) is validated correctly via
    GanMlpHandler with zero code changes outside the handler module.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST
    from benchmarks.shared.contract_validator import (
        _import_candidate,
    )

    mod = _import_candidate(gan_2d_path)
    contract = ALGORITHM_MANIFEST["gan_2d"]
    handler = get_handler(contract)
    assert isinstance(handler, GanMlpHandler)

    cls = getattr(mod, contract.class_names[contract.primary_model_type])
    model = handler.construct(cls, latent_dim=32, problem=_BEAMS2D)
    model.eval()

    family_ok, _, extras = handler.family_check(model)
    assert family_ok
    assert extras["linear_layers"]  # gan_2d's MLP has multiple Linear layers

    out = handler.forward(model, batch_size=2, latent_dim=32, problem=_BEAMS2D)
    # gan_2d's Generator.forward reshapes via ``view(B, *design_shape)``, so the
    # raw output is ``(2, 50, 100)``. The validator's downstream output-shape
    # check is numel-based, so either shape (flat or pre-reshaped) is accepted.
    assert out.shape == (2, 50, 100)
    assert out.numel() == 2 * 50 * 100


# ---------------------------------------------------------------------------
# Layer 4: family-aware construct_model (PR 4.6)
# ---------------------------------------------------------------------------


class _CGanProbe(nn.Module):
    """cgan-shaped constructor: rejects the call unless n_conds is present."""

    def __init__(self, latent_dim: int, n_conds: int, design_shape: tuple[int, ...]):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape


class _GanProbe(nn.Module):
    """gan-shaped constructor: rejects the call if n_conds is passed."""

    def __init__(self, latent_dim: int, design_shape: tuple[int, ...]):
        super().__init__()
        self.latent_dim = latent_dim
        self.design_shape = design_shape


class _Gan1dProbe(nn.Module):
    """gan_1d-shaped: canonical gan kwargs + ``design_normalizer``."""

    def __init__(
        self,
        latent_dim: int,
        design_shape: tuple[int, ...],
        design_normalizer: object,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.design_shape = design_shape
        self.design_normalizer = design_normalizer


class _CGan1dProbe(nn.Module):
    """cgan_1d-shaped: canonical cgan kwargs + TWO normalizers."""

    def __init__(
        self,
        latent_dim: int,
        n_conds: int,
        design_shape: tuple[int, ...],
        design_normalizer: object,
        conds_normalizer: object,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        self.design_normalizer = design_normalizer
        self.conds_normalizer = conds_normalizer


@pytest.mark.unit
class TestConstructModel:
    """``construct_model`` dispatches on family alone (cgan vs gan)."""

    def test_cgan_family_passes_n_conds(self) -> None:
        m = construct_model(_CGanProbe, latent_dim=32, problem=_BEAMS2D, family="cgan")
        assert m.latent_dim == 32
        assert m.n_conds == _BEAMS2D.n_conds
        assert m.design_shape == _BEAMS2D.design_shape

    def test_gan_family_omits_n_conds(self) -> None:
        # The headline assertion: gan constructors DON'T see n_conds.
        m = construct_model(_GanProbe, latent_dim=32, problem=_BEAMS2D, family="gan")
        assert m.latent_dim == 32
        assert m.design_shape == _BEAMS2D.design_shape

    def test_cgan_family_into_gan_constructor_raises_typeerror(self) -> None:
        """Wrong family routing into the wrong constructor surfaces clearly.

        Passing family="cgan" to a gan-shaped constructor tries
        ``_GanProbe(..., n_conds=...)`` which raises TypeError --
        exactly the pre-PR-4.6 failure mode the validator's
        ``check_signature`` used to hit on every gan_2d candidate.
        """
        with pytest.raises(TypeError, match="n_conds"):
            construct_model(_GanProbe, latent_dim=32, problem=_BEAMS2D, family="cgan")

    def test_diffusion_family_uses_unet_kwargs(self) -> None:
        # PR 5: diffusion routes to UNet2DConditionModel from
        # ``diffusers``. ``construct_model`` calls it with the canonical
        # engiopt-source-of-truth kwargs; verifying the call site works
        # end-to-end against the real diffusers class proves the
        # constructor signature matches.
        #
        # The public import, as the templates write it. diffusers loads its
        # exports lazily, so pyright (with diffusers installed) cannot see the
        # re-export; the ignore below and in this file's other tests is that.
        from diffusers import (
            UNet2DConditionModel,  # pyright: ignore[reportPrivateImportUsage]
        )

        model = construct_model(
            UNet2DConditionModel,
            latent_dim=32,  # unused for diffusion
            problem=_BEAMS2D,
            family="diffusion",
        )
        # The model should be a real diffusers UNet -- not a stub.
        assert isinstance(model, UNet2DConditionModel)
        # encoder_hid_dim is wired to problem.n_conds (engiopt convention).
        # construct() is typed th.Tensor | nn.Module; the diffusers isinstance
        # above can't narrow it (diffusers is untyped), so .config trips
        # union-attr only when torch is installed locally -- silence it.
        assert model.config.encoder_hid_dim == _BEAMS2D.n_conds  # type: ignore[union-attr]
        # Sample-size matches the problem's design_shape (B, 1, H, W).
        assert tuple(model.config.sample_size) == _BEAMS2D.design_shape  # type: ignore[union-attr, arg-type]

    def test_vqgan_family_uses_engiopt_canonical_kwargs(self) -> None:
        # PR 6: vqgan routes to engiopt's own ``VQGAN`` class.
        # ``construct_model`` calls it with the 13 canonical kwargs
        # from ``engiopt/vqgan/vqgan.py:793-806``. We instantiate the
        # real engiopt class to prove the full kwarg list still
        # matches; a future engiopt-side rename would surface here
        # before the live integration test catches it.
        engiopt_vqgan = pytest.importorskip(
            "engiopt.generators.vqgan.vqgan", reason="engiopt required"
        )
        cls = engiopt_vqgan.VQGAN

        model = construct_model(
            cls,
            latent_dim=32,  # engiopt VQGAN doesn't use this kwarg
            problem=_BEAMS2D,
            family="vqgan",
        )
        assert isinstance(model, cls)
        # The instantiated model is the unconditional Stage-1 VQGAN
        # (is_c=False), so it has Encoder + Decoder + Codebook
        # submodules. The Codebook is the distinctive VQ-VAE marker.
        codebook_modules = [
            type(m).__name__ for m in model.modules() if "Codebook" in type(m).__name__
        ]
        assert codebook_modules, "engiopt VQGAN must expose a Codebook submodule"

    def test_diffusion_family_rejects_unknown_class(self) -> None:
        """Calling ``construct_model(family="diffusion", model_cls=<other>)``
        with a class name that's NEITHER ``UNet2DConditionModel`` nor
        ``Unet1D`` raises a clean ``NotImplementedError`` -- not a
        confusing TypeError.

        ``check_signature`` / ``check_checkpoint`` call
        ``construct_model`` directly (bypassing ``get_handler``), so
        the gate on ``model_cls.__name__`` is what prevents an
        unknown candidate from being constructed with kwargs meant
        for a sibling architecture. PR 8 added the Unet1D arm; this
        test pins that the gate still rejects ANY OTHER class name.
        """

        class WeirdDiffuserBackbone:
            def __init__(self, *_args, **_kwargs):
                pass

        with pytest.raises(NotImplementedError, match="UNet2DConditionModel"):
            construct_model(
                WeirdDiffuserBackbone,
                latent_dim=32,
                problem=_BEAMS2D,
                family="diffusion",
            )

    def test_diffusion_family_uses_unet1d_when_class_matches(self) -> None:
        """PR 8: the diffusion branch dispatches on ``model_cls.__name__``;
        when given the real ``Unet1D`` from ``denoising_diffusion_pytorch``,
        construct_model passes ``dim=_UNET1D_DIM``, ``channels=_UNET1D_CHANNELS``
        (NOT the 10 diffusers kwargs). Pins the multi-class dispatch
        independently of the live integration test.
        """
        denoising = pytest.importorskip(
            "denoising_diffusion_pytorch", reason="denoising_diffusion_pytorch required"
        )
        model = construct_model(
            denoising.Unet1D,
            latent_dim=32,  # unused for diffusion
            problem=_BEAMS2D,
            family="diffusion",
        )
        assert isinstance(model, denoising.Unet1D)
        # channels==_UNET1D_CHANNELS is wired through; the only kwarg
        # that's plumbed by problem ("dim" is fixed at engiopt's
        # canonical default).
        assert model.channels == _UNET1D_CHANNELS

    def test_pixelcnn_family_uses_engiopt_canonical_kwargs(self) -> None:
        """PR 8: pixelcnn routes to engiopt's ``PixelCNNpp`` class.
        ``construct_model`` calls it with the 7 canonical kwargs from
        ``pixel_cnn_pp_2d.py:729-737``. Instantiating the real class
        proves the full kwarg list still matches; an engiopt-side
        rename surfaces here before the live integration test catches
        it.
        """
        engiopt_pixelcnn = pytest.importorskip(
            "engiopt.generators.pixel_cnn_pp_2d.pixel_cnn_pp_2d",
            reason="engiopt required",
        )
        cls = engiopt_pixelcnn.PixelCNNpp

        model = construct_model(
            cls,
            latent_dim=32,  # unused -- PixelCNN has no latent input
            problem=_BEAMS2D,
            family="pixelcnn",
        )
        assert isinstance(model, cls)
        # The distinctive structural marker: masked DownShifted convs
        # at the input layer (autoregressive masking).
        masked_convs = [
            type(m).__name__
            for m in model.modules()
            if "DownShifted" in type(m).__name__
        ]
        assert masked_convs, "engiopt PixelCNNpp must expose DownShifted* convs"

    def test_unsupported_family_raises_with_actionable_message(self) -> None:
        """Sanity guard: every shipped family today has a branch
        (cgan / vae / gan / diffusion / vqgan / pixelcnn). The
        fallthrough still has to fire for a genuinely unknown family
        name -- e.g. an OVERRIDES typo. ``surrogate`` is a stand-in
        for any family with no construct branch.
        """
        with pytest.raises(NotImplementedError, match="unknown family"):
            construct_model(
                _CGanProbe, latent_dim=32, problem=_BEAMS2D, family="surrogate"
            )

    def test_vae_family_uses_cgan_branch(self) -> None:
        """``"vae"`` is a member of :data:`CONDITIONAL_FAMILIES` (PR 7c),
        so ``construct_model("vae")`` goes through the same branch as
        ``construct_model("cgan")`` -- ``(latent_dim, n_conds,
        design_shape)`` signature. Pins this so a future split of the
        vae vs cgan kwargs doesn't silently drop n_conds.
        """
        model = construct_model(
            _CGanProbe, latent_dim=8, problem=_BEAMS2D, family="vae"
        )
        assert model.latent_dim == 8
        assert model.n_conds == _BEAMS2D.n_conds
        assert model.design_shape == _BEAMS2D.design_shape

    def test_gan_family_auto_detects_design_normalizer(self) -> None:
        """PR 7d: a Generator whose ``__init__`` declares
        ``design_normalizer`` gets a :class:`_DummyNormalizer`
        injected automatically -- the gan_1d shape. Pins the
        auto-detect path so existing gan_2d candidates (no
        normalizer kwarg) keep working unchanged.
        """
        model = construct_model(
            _Gan1dProbe, latent_dim=8, problem=_BEAMS2D, family="gan"
        )
        assert model.latent_dim == 8
        assert isinstance(model.design_normalizer, _DummyNormalizer)

    def test_cgan_family_auto_detects_both_normalizers(self) -> None:
        """PR 7d: cgan_1d's Generator declares TWO normalizer kwargs.
        Both get auto-detected and injected -- the headline assertion
        of this PR for the cgan branch.
        """
        model = construct_model(
            _CGan1dProbe, latent_dim=8, problem=_BEAMS2D, family="cgan"
        )
        assert model.latent_dim == 8
        assert model.n_conds == _BEAMS2D.n_conds
        assert isinstance(model.design_normalizer, _DummyNormalizer)
        assert isinstance(model.conds_normalizer, _DummyNormalizer)

    def test_gan_family_without_normalizer_unchanged(self) -> None:
        """Sanity guard: a gan-shaped constructor WITHOUT
        ``design_normalizer`` (the gan_2d shape) gets no injection
        and no extra TypeError. Pins zero-touch on existing handlers.
        """
        model = construct_model(_GanProbe, latent_dim=8, problem=_BEAMS2D, family="gan")
        assert model.latent_dim == 8
        assert not hasattr(model, "design_normalizer")

    def test_gan_family_bezier_detour(self) -> None:
        """PR 7e: a gan-family Generator that declares
        ``n_control_points`` triggers the bezier branch in
        ``construct_model``. Canonical engiopt kwargs are injected
        (noise_dim=10, n_control_points=32, n_data_points=192),
        ``design_shape`` is OMITTED (bezier Generators don't take
        it), and ``design_scalars_normalizer`` gets a
        :class:`_DummyNormalizer` -- distinct from the gan_1d
        ``design_normalizer`` plumbing.
        """
        model = construct_model(
            _ToyBezierGenerator, latent_dim=4, problem=_BEAMS2D, family="gan"
        )
        assert model.latent_dim == 4
        assert model.noise_dim == _BEZIER_NOISE_DIM
        assert model.n_control_points == _BEZIER_N_CONTROL_POINTS
        assert model.n_data_points == _BEZIER_N_DATA_POINTS
        assert isinstance(model.design_scalars_normalizer, _DummyNormalizer)
        # Sanity: design_shape didn't sneak through. (_ToyBezierGenerator
        # doesn't declare it, so passing it would raise TypeError --
        # the assertion here is implicit in construction succeeding.)
        assert not hasattr(model, "design_shape")


@pytest.mark.unit
class TestDummyNormalizer:
    """``_DummyNormalizer`` mirrors engiopt's per-algo Normalizer API."""

    def test_normalize_denormalize_round_trip(self) -> None:
        # With min=zeros, max=ones, normalize(denormalize(x)) ~= x
        # (up to numerical precision and the eps fudge factor).
        norm = _make_dummy_normalizer((4,))
        x = th.tensor([0.25, 0.5, 0.75, 1.0])
        round_trip = norm.normalize(norm.denormalize(x))
        assert th.allclose(round_trip, x, atol=1e-5)

    def test_preserves_input_shape(self) -> None:
        """The validator only cares about output shape, not values.
        Per-element design normalization must preserve tensor shape.
        """
        norm = _make_dummy_normalizer((50, 100))
        x = th.randn(8, 50, 100)
        assert norm.normalize(x).shape == x.shape
        assert norm.denormalize(x).shape == x.shape

    def test_is_not_nn_module(self) -> None:
        """Crucial: engiopt's Normalizer isn't an ``nn.Module``, so
        the Generator stores it as a plain attribute. If
        :class:`_DummyNormalizer` were an ``nn.Module``, its zero/one
        buffers would silently leak into the model's ``state_dict``
        and break the check_checkpoint round-trip.
        """
        norm = _make_dummy_normalizer((4,))
        assert not isinstance(norm, nn.Module)


@pytest.mark.unit
class TestSignatureTakes:
    """``_signature_takes`` introspects ``__init__`` params."""

    def test_detects_declared_kwarg(self) -> None:
        assert _signature_takes(_Gan1dProbe, "design_normalizer") is True
        assert _signature_takes(_CGan1dProbe, "design_normalizer") is True
        assert _signature_takes(_CGan1dProbe, "conds_normalizer") is True

    def test_returns_false_when_kwarg_absent(self) -> None:
        # gan_2d shape: only (latent_dim, design_shape).
        assert _signature_takes(_GanProbe, "design_normalizer") is False
        # cgan_2d shape: only (latent_dim, n_conds, design_shape).
        assert _signature_takes(_CGanProbe, "design_normalizer") is False
        assert _signature_takes(_CGanProbe, "conds_normalizer") is False

    def test_returns_false_on_signature_introspection_failure(self) -> None:
        """C-extension classes have no Python-level signature.
        ``inspect.signature`` raises ``ValueError`` on them; the
        helper must swallow it and return False rather than crash
        construct_model on every validation run.
        """
        # ``object.__init__`` is a C-implemented slot; introspecting
        # it raises ValueError on most Python versions. If a future
        # Python actually exposes a signature here, the test still
        # passes because the kwarg won't be found.
        result = _signature_takes(object, "design_normalizer")
        assert result is False


@pytest.mark.unit
def test_handlers_construct_delegate_to_construct_model() -> None:
    """``*Handler.construct`` methods are thin wrappers around
    :func:`construct_model` -- one source of truth for the per-family
    constructor kwargs.
    """
    cgan = CGanCnnHandler().construct(_CGanProbe, latent_dim=8, problem=_BEAMS2D)
    assert cgan.latent_dim == 8
    assert cgan.n_conds == _BEAMS2D.n_conds

    gan = GanMlpHandler().construct(_GanProbe, latent_dim=8, problem=_BEAMS2D)
    assert gan.latent_dim == 8
    assert not hasattr(gan, "n_conds")  # gan constructor never received n_conds

    # Diffusion handler delegates to construct_model("diffusion") -- the
    # same path :class:`TestConstructModel.test_diffusion_family_uses_unet_kwargs`
    # exercises end-to-end against the real diffusers UNet.
    from diffusers import (
        UNet2DConditionModel,  # pyright: ignore[reportPrivateImportUsage]
    )

    diffusion_model = DiffusionHandler().construct(
        UNet2DConditionModel, latent_dim=8, problem=_BEAMS2D
    )
    assert isinstance(diffusion_model, UNet2DConditionModel)


# ---------------------------------------------------------------------------
# Layer 1c: DiffusionHandler
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDiffusionHandler:
    """Construct + forward + family_check against the real diffusers UNet.

    Unlike the cgan / gan handler tests (which exercise toy
    nn.Module candidates), diffusion's constructor signature has ten
    specific kwargs and the only realistic ``model_cls`` is
    ``UNet2DConditionModel`` itself. Using the real class makes these
    tests load-bearing: a future construct_model refactor that
    breaks the kwarg list shows up here, not only in the live engiopt
    integration test.
    """

    def test_construct_returns_diffusers_unet(self) -> None:
        from diffusers import (
            UNet2DConditionModel,  # pyright: ignore[reportPrivateImportUsage]
        )

        model = DiffusionHandler().construct(
            UNet2DConditionModel, latent_dim=32, problem=_BEAMS2D
        )
        assert isinstance(model, UNet2DConditionModel)
        # construct() typed th.Tensor | nn.Module; see note above -- the
        # untyped-diffusers isinstance can't narrow, so .config trips
        # union-attr only with torch installed.
        assert model.config.encoder_hid_dim == _BEAMS2D.n_conds  # type: ignore[union-attr]

    def test_forward_returns_noise_prediction_matching_input_shape(self) -> None:
        from diffusers import (
            UNet2DConditionModel,  # pyright: ignore[reportPrivateImportUsage]
        )

        handler = DiffusionHandler()
        model = handler.construct(UNet2DConditionModel, latent_dim=32, problem=_BEAMS2D)
        out = handler.forward(model, batch_size=2, latent_dim=32, problem=_BEAMS2D)
        # Noise prediction shape matches the noisy input: (B, 1, H, W).
        assert out.shape == (2, 1, *_BEAMS2D.design_shape)

    def test_family_check_passes_on_unet_with_cross_attention(self) -> None:
        from diffusers import (
            UNet2DConditionModel,  # pyright: ignore[reportPrivateImportUsage]
        )

        handler = DiffusionHandler()
        model = handler.construct(UNet2DConditionModel, latent_dim=32, problem=_BEAMS2D)
        ok, detail, extras = handler.family_check(model)
        assert ok is True
        assert extras["attention_modules"], (
            "diffusers UNet must expose attention/transformer submodules"
        )
        assert "attention" in detail.lower() or "transformer" in detail.lower()

    def test_family_check_fails_on_pure_conv_generator(self) -> None:
        """A naive ConvNet (no attention) is NOT the diffusion family.

        Mirrors the cgan/gan family-check tests: if an agent submits a
        pure-Conv generator under ``diffusion_2d_cond``, the family
        invariant rejects it.
        """

        class _PlainCnn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.deconv = nn.ConvTranspose2d(1, 1, kernel_size=3, padding=1)

            def forward(self, x: th.Tensor) -> th.Tensor:
                return self.deconv(x)

        ok, _detail, extras = DiffusionHandler().family_check(_PlainCnn())
        assert ok is False
        assert extras["attention_modules"] == []


# ---------------------------------------------------------------------------
# Layer 1d: VqganHandler (PR 6)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestVqganHandler:
    """Construct + forward + family_check against the real engiopt VQGAN.

    Unlike the cgan / gan handler tests (which use toy nn.Module
    candidates), VQGAN's constructor takes 13 specific kwargs and the
    only realistic ``model_cls`` is engiopt's ``VQGAN`` class.
    Importing it directly proves the full kwarg list still matches
    engiopt's API -- a future engiopt-side rename or signature change
    surfaces here before the live integration test catches it.
    """

    def test_construct_returns_engiopt_vqgan(self) -> None:
        engiopt_vqgan = pytest.importorskip("engiopt.generators.vqgan.vqgan")
        model = VqganHandler().construct(
            engiopt_vqgan.VQGAN, latent_dim=32, problem=_BEAMS2D
        )
        assert isinstance(model, engiopt_vqgan.VQGAN)

    def test_forward_resizes_to_problem_design_shape(self) -> None:
        """The eval companion resizes VQGAN's ``(B, 1, 128, 128)`` decoded
        output back to ``problem.design_shape`` (see
        ``evaluate_vqgan.py:181-182``). VqganHandler.forward mirrors
        that so the validator's numel-based output-shape check passes
        regardless of which (vqgan, problem) pair is being validated.
        """
        engiopt_vqgan = pytest.importorskip("engiopt.generators.vqgan.vqgan")
        handler = VqganHandler()
        model = handler.construct(engiopt_vqgan.VQGAN, latent_dim=32, problem=_BEAMS2D)
        out = handler.forward(model, batch_size=2, latent_dim=32, problem=_BEAMS2D)
        # Resized back to beams2d's (50, 100). numel matches the
        # validator's downstream assertion.
        assert out.shape == (2, 1, *_BEAMS2D.design_shape)
        assert out.numel() == 2 * 50 * 100

    def test_forward_handles_different_problem_shapes(self) -> None:
        """The resize step adapts to whichever problem we pair vqgan
        with -- different design_shape, same VQGAN output. Verifies the
        handler isn't accidentally hard-coded to beams2d.
        """
        engiopt_vqgan = pytest.importorskip("engiopt.generators.vqgan.vqgan")
        photonics = ProblemContract(
            problem_id="photonics2d", design_shape=(120, 120), n_conds=3
        )
        handler = VqganHandler()
        model = handler.construct(engiopt_vqgan.VQGAN, latent_dim=32, problem=photonics)
        out = handler.forward(model, batch_size=2, latent_dim=32, problem=photonics)
        assert out.shape == (2, 1, 120, 120)

    @pytest.mark.parametrize(
        ("problem_id", "design_shape", "n_conds"),
        [
            ("power_electronics", (20,), 0),  # 1D
            ("heatconduction3d", (8, 8, 8), 2),  # 3D
        ],
    )
    def test_forward_rejects_non_2d_problems_with_clear_message(
        self, problem_id: str, design_shape: tuple[int, ...], n_conds: int
    ) -> None:
        """VQGAN is a 2D algorithm; pairing it with a 1D or 3D problem
        is unsupported. The guard fires with a clear ``ValueError``
        BEFORE PyTorch's bilinear ``F.interpolate`` raises a cryptic
        shape error (1D/3D shapes can't be bilinear-interpolated from
        a 4D input). This is the unsupported (problem, algorithm)
        combo path the SUPPORTED_PAIRS grid (PR 9) will exclude --
        the guard pins the contract so an off-grid call is loud and
        diagnostic.
        """
        engiopt_vqgan = pytest.importorskip("engiopt.generators.vqgan.vqgan")
        bad_problem = ProblemContract(
            problem_id=problem_id, design_shape=design_shape, n_conds=n_conds
        )
        # Construction is shape-agnostic -- engiopt's canonical kwargs
        # don't depend on problem.design_shape, so building succeeds.
        handler = VqganHandler()
        model = handler.construct(
            engiopt_vqgan.VQGAN, latent_dim=32, problem=bad_problem
        )
        with pytest.raises(ValueError, match="only supports 2D problems"):
            handler.forward(model, batch_size=2, latent_dim=32, problem=bad_problem)

    def test_family_check_passes_on_engiopt_vqgan_with_codebook(self) -> None:
        engiopt_vqgan = pytest.importorskip("engiopt.generators.vqgan.vqgan")
        handler = VqganHandler()
        model = handler.construct(engiopt_vqgan.VQGAN, latent_dim=32, problem=_BEAMS2D)
        ok, detail, extras = handler.family_check(model)
        assert ok is True
        assert extras["codebook_modules"], (
            "engiopt VQGAN must expose a Codebook submodule"
        )
        assert "codebook" in detail.lower() or "VQ-VAE" in detail

    def test_family_check_fails_on_plain_autoencoder(self) -> None:
        """A plain AE without a codebook is NOT the VQGAN family.

        The discrete-latent codebook is the distinctive VQ-VAE
        structure that separates VQGAN from a vanilla autoencoder; if
        an agent submits a plain AE under ``vqgan``, family_check
        rejects it.
        """

        class _PlainAe(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.enc = nn.Conv2d(1, 8, kernel_size=3, padding=1)
                self.dec = nn.ConvTranspose2d(8, 1, kernel_size=3, padding=1)

            def forward(self, x: th.Tensor) -> th.Tensor:
                return self.dec(self.enc(x))

        ok, _detail, extras = VqganHandler().family_check(_PlainAe())
        assert ok is False
        assert extras["codebook_modules"] == []


# ---------------------------------------------------------------------------
# Layer 1e: VaeHandler  (PR 7c)
# ---------------------------------------------------------------------------


class _ToyVaeGenerator3D(nn.Module):
    """Minimal cgan_vae Generator3D-shaped class.

    Takes ``(B, L)`` flat z + ``(B, N)`` flat c (Generator3D's actual
    forward signature -- it reshapes internally). Output is always
    ``(B, 1, 16, 16, 16)`` regardless of design_shape, mimicking the
    hardcoded 64^3 emission of the real engiopt class -- but scaled
    down so we can exercise the center-crop path with toy-sized
    problems without burning RAM on a real 64^3 stack.
    """

    def __init__(self, latent_dim: int, n_conds: int, design_shape: tuple[int, ...]):
        super().__init__()
        self.design_shape = design_shape
        # ConvTranspose3d(L+N, 1, kernel_size=16) over (B, L+N, 1, 1, 1)
        # yields (B, 1, 16, 16, 16) -- our toy "hardcoded" volume.
        self.deconv = nn.ConvTranspose3d(latent_dim + n_conds, 1, kernel_size=16)

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        # Reshape both to (B, *, 1, 1, 1) -- exactly what the real
        # Generator3D does internally.
        z = z.view(z.size(0), z.size(1), 1, 1, 1)
        c = c.view(c.size(0), c.size(1), 1, 1, 1)
        return self.deconv(th.cat([z, c], dim=1))


@pytest.mark.unit
class TestVaeHandler:
    """Construct + forward + family_check for cgan_vae's Generator3D."""

    def test_construct_passes_n_conds_via_vae_branch(self) -> None:
        """``construct_model("vae")`` shares the cgan branch (``"vae"``
        is in :data:`CONDITIONAL_FAMILIES`), so n_conds is threaded
        through. Pins the configuration so a future split of the cgan
        vs vae kwargs doesn't silently lose n_conds.
        """
        handler = VaeHandler()
        problem = ProblemContract(problem_id="hc3d", design_shape=(8, 8, 8), n_conds=2)
        model = handler.construct(_ToyVaeGenerator3D, latent_dim=16, problem=problem)
        assert isinstance(model, _ToyVaeGenerator3D)

    def test_forward_uses_flat_z_and_flat_c(self) -> None:
        """Unlike :class:`CGanCnnHandler` (which pre-shapes z as
        ``(B, L, 1, 1, 1)``), VaeHandler feeds flat ``(B, L)`` z +
        ``(B, N)`` c -- because Generator3D reshapes internally. Pins
        the differentiating shape convention between the two CNN-3D
        handlers.
        """
        handler = VaeHandler()
        problem = ProblemContract(problem_id="hc3d", design_shape=(8, 8, 8), n_conds=2)
        model = handler.construct(_ToyVaeGenerator3D, latent_dim=16, problem=problem)
        model.eval()
        out = handler.forward(model, batch_size=2, latent_dim=16, problem=problem)
        # Toy Generator3D emits (B, 1, 16, 16, 16); handler center-crops
        # to design_shape=(8, 8, 8).
        assert out.shape == (2, 1, 8, 8, 8)

    def test_forward_skips_crop_when_output_is_smaller(self) -> None:
        """The center-crop only fires when every output spatial dim is
        ``>=`` the corresponding ``design_shape`` dim. A pairing with
        a problem whose shape exceeds the generator's emission must
        flow through to the validator's "not reshapeable" branch --
        same gate :class:`CGanCnnHandler` uses for Generator3D.
        """
        handler = VaeHandler()
        # Generator emits 16^3; problem asks for 20^3 -> crop skipped,
        # validator downstream sees the mismatch.
        problem = ProblemContract(
            problem_id="hc3d_big", design_shape=(20, 20, 20), n_conds=2
        )
        model = handler.construct(_ToyVaeGenerator3D, latent_dim=16, problem=problem)
        model.eval()
        out = handler.forward(model, batch_size=2, latent_dim=16, problem=problem)
        # Raw 16^3 output, no crop -- the mismatch surfaces downstream
        # in the validator's shape-check path.
        assert out.shape == (2, 1, 16, 16, 16)

    def test_family_check_passes_on_conv3d_generator(self) -> None:
        handler = VaeHandler()
        model = _ToyVaeGenerator3D(16, 2, (8, 8, 8))
        ok, detail, extras = handler.family_check(model)
        assert ok is True
        assert "ConvTranspose3d" in extras["conv_layers"]
        assert "volumetric" in detail or "conv" in detail.lower()

    def test_family_check_fails_on_pure_mlp(self) -> None:
        """A pure-MLP generator (no Conv* layer) is the wrong family
        for cgan_vae -- Generator3D's signature is volumetric
        upsampling via Conv3d. Same negative test pattern as
        :class:`CGanCnnHandler` / :class:`GanCnnHandler`.
        """
        handler = VaeHandler()
        # Reuse the existing flat-MLP toy from layer 1b -- 2D shape
        # is fine here; we're only checking family_check rejects
        # non-Conv generators.
        model = _ToyGanMlpGenerator(16, (50, 100))
        ok, _detail, extras = handler.family_check(model)
        assert ok is False
        assert extras["conv_layers"] == []


@pytest.mark.unit
def test_cgan_vae_real_source_passes_under_vae_handler(
    cgan_vae_path: Path,
) -> None:
    """The canonical cgan_vae source builds + runs + family-checks cleanly.

    Validates PR 7c's headline: the real engiopt Generator3D (with its
    5-stage 64^3 upsampling stack) passes every VaeHandler check on a
    realistic 3D problem. Mirrors the live-engiopt integration
    tests for cgan_cnn_2d / gan_2d / vqgan -- a regression in any of:
    cgan_vae's constructor signature, Generator3D's forward, or the
    OVERRIDE's ``primary_checkpoint_key`` (PR 7b) surfaces here.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST
    from benchmarks.shared.contract_validator import _import_candidate

    mod = _import_candidate(cgan_vae_path)
    contract = ALGORITHM_MANIFEST["cgan_vae"]
    handler = get_handler(contract)
    assert isinstance(handler, VaeHandler)

    cls = getattr(mod, contract.class_names[contract.primary_model_type])
    # heatconduction3d-shaped problem -- the realistic pairing for
    # cgan_vae's volumetric generator (the SUPPORTED_PAIRS grid in
    # PR 9 will likely pair them).
    problem = ProblemContract(
        problem_id="heatconduction3d", design_shape=(51, 51, 51), n_conds=2
    )
    model = handler.construct(cls, latent_dim=64, problem=problem)
    model.eval()

    family_ok, _, _ = handler.family_check(model)
    assert family_ok

    out = handler.forward(model, batch_size=2, latent_dim=64, problem=problem)
    assert out.shape == (2, 1, 51, 51, 51)
    assert out.numel() == 2 * 51 * 51 * 51


# ---------------------------------------------------------------------------
# Layer 1f: GanBezierHandler (PR 7e)
# ---------------------------------------------------------------------------


class _ToyBezierLayer(nn.Module):
    """Single ``BezierLayer`` substring-matched submodule for family_check."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(1, 1)

    def forward(self, x: th.Tensor) -> th.Tensor:
        return self.lin(x)


class _ToyBezierGenerator(nn.Module):
    """Minimal gan_bezier-shaped Generator.

    The 5 required engiopt kwargs + a flat-z + flat-c forward
    returning a 6-tuple of correctly-shaped tensors -- mirrors the
    real engiopt Generator's behavioural contract without the
    intermediate MLP / CPW / Bezier machinery.
    """

    def __init__(
        self,
        latent_dim: int,
        noise_dim: int,
        n_control_points: int,
        n_data_points: int,
        design_scalars_normalizer: object,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.noise_dim = noise_dim
        self.n_control_points = n_control_points
        self.n_data_points = n_data_points
        self.design_scalars_normalizer = design_scalars_normalizer
        # The handler's family_check looks for a ``Bezier``-named
        # submodule; this satisfies the substring match without
        # pulling in the real CPWGenerator etc.
        self.bezier_layer = _ToyBezierLayer()

    def forward(
        self, c: th.Tensor, z: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        # Mirror the real engiopt 6-tuple shape so the handler's
        # ``out[0]`` unwrap behaves the same.
        b = c.size(0)
        dp = th.zeros(b, 2, self.n_data_points)
        cp = th.zeros(b, 2, self.n_control_points)
        w = th.zeros(b, 1, self.n_control_points)
        ub = th.zeros(b, 1, self.n_data_points)
        db = th.zeros(b, self.n_data_points)
        sf = th.zeros(b, 1)
        return dp, cp, w, ub, db, sf


@pytest.mark.unit
class TestGanBezierHandler:
    """Construct + forward + family_check on bezier-shaped candidates."""

    def test_construct_passes_bezier_kwargs(self) -> None:
        handler = GanBezierHandler()
        model = handler.construct(_ToyBezierGenerator, latent_dim=4, problem=_BEAMS2D)
        assert isinstance(model, _ToyBezierGenerator)
        # Canonical engiopt values come from the module-level constants.
        assert model.noise_dim == _BEZIER_NOISE_DIM
        assert model.n_control_points == _BEZIER_N_CONTROL_POINTS
        assert model.n_data_points == _BEZIER_N_DATA_POINTS
        # The design_scalars_normalizer is auto-detected + injected as
        # a _DummyNormalizer (same mechanism as gan_1d -- PR 7d).
        assert isinstance(model.design_scalars_normalizer, _DummyNormalizer)

    def test_forward_unwraps_dp_from_6_tuple(self) -> None:
        """The headline assertion: forward returns a Tensor, not a
        tuple. dp is the first element of engiopt's 6-tuple return
        and has shape ``(B, 2, n_data_points)``.
        """
        handler = GanBezierHandler()
        model = handler.construct(_ToyBezierGenerator, latent_dim=4, problem=_BEAMS2D)
        model.eval()
        out = handler.forward(model, batch_size=3, latent_dim=4, problem=_BEAMS2D)
        assert isinstance(out, th.Tensor)
        assert out.shape == (3, 2, _BEZIER_N_DATA_POINTS)

    def test_family_check_passes_on_bezier_layer_submodule(self) -> None:
        handler = GanBezierHandler()
        model = handler.construct(_ToyBezierGenerator, latent_dim=4, problem=_BEAMS2D)
        ok, detail, extras = handler.family_check(model)
        assert ok is True
        assert any("Bezier" in n for n in extras["bezier_modules"])
        assert "bezier" in detail.lower()

    def test_family_check_fails_on_plain_mlp(self) -> None:
        """A plain MLP generator (no Bezier submodule) is the wrong
        family for gan_bezier. The bezier curve-evaluation block is
        the distinctive structure -- same negative test pattern as
        :class:`VqganHandler` (codebook) and :class:`DiffusionHandler`
        (attention).
        """
        handler = GanBezierHandler()
        model = _ToyGanMlpGenerator(4, (50, 100))
        ok, _detail, extras = handler.family_check(model)
        assert ok is False
        assert extras["bezier_modules"] == []


@pytest.mark.unit
def test_gan_bezier_real_source_passes_under_gan_bezier_handler(
    gan_bezier_path: Path,
) -> None:
    """The canonical gan_bezier source builds + runs + family-checks
    cleanly. Validates PR 7e's headline assertion: the real engiopt
    Generator's 12-arg constructor, ``(c, z)`` forward signature, and
    6-tuple output all flow through the handler without code changes
    outside ``family_handlers.py``.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST
    from benchmarks.shared.contract_validator import _import_candidate

    mod = _import_candidate(gan_bezier_path)
    contract = ALGORITHM_MANIFEST["gan_bezier"]
    handler = get_handler(contract)
    assert isinstance(handler, GanBezierHandler)

    cls = getattr(mod, contract.class_names[contract.primary_model_type])
    # The airfoil problem isn't in PROBLEM_MANIFEST (engibench
    # introspection fails on its Dict design_space); build a
    # synthetic ProblemContract with the canonical UIUC shape so the
    # forward output dimension matches.
    problem = ProblemContract(
        problem_id="airfoil",
        design_shape=(2, _BEZIER_N_DATA_POINTS),
        n_conds=0,
    )
    model = handler.construct(cls, latent_dim=4, problem=problem)
    model.eval()

    family_ok, _, _ = handler.family_check(model)
    assert family_ok

    out = handler.forward(model, batch_size=2, latent_dim=4, problem=problem)
    assert out.shape == (2, 2, _BEZIER_N_DATA_POINTS)


# ---------------------------------------------------------------------------
# Layer 1g: PixelCnnHandler (PR 8) -- autoregressive masked-conv
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPixelCnnHandler:
    """Construct + forward + family_check against the real engiopt PixelCNNpp.

    Unlike toy-class tests for the gan / cgan handlers, PixelCNN's
    constructor takes 7 specific kwargs and the only realistic
    ``model_cls`` is engiopt's ``PixelCNNpp`` -- importing it
    directly proves the kwarg list still matches engiopt's API.
    """

    def test_construct_returns_engiopt_pixelcnnpp(self) -> None:
        engiopt_pixelcnn = pytest.importorskip(
            "engiopt.generators.pixel_cnn_pp_2d.pixel_cnn_pp_2d"
        )
        model = PixelCnnHandler().construct(
            engiopt_pixelcnn.PixelCNNpp, latent_dim=32, problem=_BEAMS2D
        )
        assert isinstance(model, engiopt_pixelcnn.PixelCNNpp)

    def test_forward_returns_distribution_params_shape(self) -> None:
        """Headline assertion: forward returns the mixture-of-logistics
        parameter tensor with shape ``(B, 3*nr_logistic_mix, H, W)``.
        NOT a sampled image -- sampling is autoregressive and needs
        the engiopt loop (out of scope for the contract validator).
        """
        engiopt_pixelcnn = pytest.importorskip(
            "engiopt.generators.pixel_cnn_pp_2d.pixel_cnn_pp_2d"
        )
        # A tiny shape so the test doesn't burn RAM. PixelCNN++ scales
        # quadratically in design shape; 16x16 keeps the smoke fast.
        small = ProblemContract(problem_id="tiny", design_shape=(16, 16), n_conds=2)
        handler = PixelCnnHandler()
        model = handler.construct(
            engiopt_pixelcnn.PixelCNNpp, latent_dim=32, problem=small
        )
        out = handler.forward(model, batch_size=2, latent_dim=32, problem=small)
        # 3*nr_logistic_mix is the per-pixel parameterization
        # (mu + log_sigma + logits, all per mixture component).
        assert out.shape == (2, 3 * _PIXELCNN_NR_LOGISTIC_MIX, 16, 16)

    @pytest.mark.parametrize(
        ("problem_id", "design_shape", "n_conds"),
        [
            ("power_electronics", (20,), 0),  # 1D
            ("heatconduction3d", (8, 8, 8), 2),  # 3D
        ],
    )
    def test_forward_rejects_non_2d_problems_with_clear_message(
        self, problem_id: str, design_shape: tuple[int, ...], n_conds: int
    ) -> None:
        """PixelCNN is a 2D-only model (masked Conv2d throughout).
        Pairing with a 1D or 3D problem is unsupported -- guard fires
        with ``ValueError`` BEFORE PyTorch raises a cryptic shape
        error. Mirrors :class:`VqganHandler`'s 2D-only guard.
        """
        engiopt_pixelcnn = pytest.importorskip(
            "engiopt.generators.pixel_cnn_pp_2d.pixel_cnn_pp_2d"
        )
        bad = ProblemContract(
            problem_id=problem_id, design_shape=design_shape, n_conds=n_conds
        )
        handler = PixelCnnHandler()
        # Construction is shape-agnostic -- the kwargs come from
        # canonical Args defaults + n_conds, no design_shape.
        model = handler.construct(
            engiopt_pixelcnn.PixelCNNpp, latent_dim=32, problem=bad
        )
        with pytest.raises(ValueError, match="only supports 2D problems"):
            handler.forward(model, batch_size=2, latent_dim=32, problem=bad)

    def test_family_check_passes_on_engiopt_pixelcnnpp(self) -> None:
        engiopt_pixelcnn = pytest.importorskip(
            "engiopt.generators.pixel_cnn_pp_2d.pixel_cnn_pp_2d"
        )
        handler = PixelCnnHandler()
        model = handler.construct(
            engiopt_pixelcnn.PixelCNNpp, latent_dim=32, problem=_BEAMS2D
        )
        ok, detail, extras = handler.family_check(model)
        assert ok is True
        assert extras["masked_conv_modules"]
        assert "masked" in detail.lower() or "autoregressive" in detail.lower()

    def test_family_check_fails_on_plain_conv(self) -> None:
        """A plain Conv generator (no DownShifted masking) is not the
        PixelCNN family. The autoregressive structure is the
        distinguishing feature."""

        class _PlainConv(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv2d(1, 1, kernel_size=3, padding=1)

            def forward(self, x: th.Tensor) -> th.Tensor:
                return self.conv(x)

        ok, _detail, extras = PixelCnnHandler().family_check(_PlainConv())
        assert ok is False
        assert extras["masked_conv_modules"] == []


@pytest.mark.unit
def test_pixel_cnn_pp_2d_real_source_passes_under_pixel_cnn_handler(
    pixel_cnn_pp_2d_path: Path,
) -> None:
    """The canonical pixel_cnn_pp_2d source builds + runs + family-checks
    cleanly. Mirrors the live-engiopt integration tests for the other
    PR 7+ handlers.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST
    from benchmarks.shared.contract_validator import _import_candidate

    mod = _import_candidate(pixel_cnn_pp_2d_path)
    contract = ALGORITHM_MANIFEST["pixel_cnn_pp_2d"]
    handler = get_handler(contract)
    assert isinstance(handler, PixelCnnHandler)

    cls = getattr(mod, contract.class_names[contract.primary_model_type])
    # Small 2D shape -- 16x16 keeps the test fast.
    problem = ProblemContract(problem_id="tiny", design_shape=(16, 16), n_conds=2)
    model = handler.construct(cls, latent_dim=32, problem=problem)
    model.eval()

    ok, _detail, _extras = handler.family_check(model)
    assert ok

    out = handler.forward(model, batch_size=2, latent_dim=32, problem=problem)
    assert out.shape == (2, 3 * _PIXELCNN_NR_LOGISTIC_MIX, 16, 16)


# ---------------------------------------------------------------------------
# Layer 1h: Diffusion1dHandler (PR 8) -- denoising_diffusion_pytorch Unet1D
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDiffusion1dHandler:
    """Construct + forward + family_check against the real Unet1D class."""

    def test_construct_returns_real_unet1d(self) -> None:
        denoising = pytest.importorskip("denoising_diffusion_pytorch")
        model = Diffusion1dHandler().construct(
            denoising.Unet1D, latent_dim=32, problem=_BEAMS2D
        )
        assert isinstance(model, denoising.Unet1D)

    def test_forward_returns_input_shape(self) -> None:
        """Headline assertion: Unet1D forward returns a Tensor with the
        SAME shape as the input. The validator's downstream output
        check only needs a Tensor (not a tuple, no ``.sample`` unwrap).
        """
        denoising = pytest.importorskip("denoising_diffusion_pytorch")
        handler = Diffusion1dHandler()
        # 1D problem with a small seq_length so the test is fast.
        problem = ProblemContract(problem_id="tiny_1d", design_shape=(64,), n_conds=0)
        model = handler.construct(denoising.Unet1D, latent_dim=32, problem=problem)
        out = handler.forward(model, batch_size=2, latent_dim=32, problem=problem)
        assert out.shape == (2, _UNET1D_CHANNELS, 64)

    def test_forward_flattens_multi_dim_design_shape(self) -> None:
        """Unet1D operates on flat sequences. For multi-dim problems
        the handler flattens ``design_shape`` to ``prod(design_shape)``
        -- mirrors what engiopt's diffusion_1d.py:179 does with
        GaussianDiffusion1D's ``seq_length=np.prod(design_shape)``.
        Pins this so a future refactor doesn't accidentally try to
        pass a multi-dim tensor to Unet1D.
        """
        denoising = pytest.importorskip("denoising_diffusion_pytorch")
        handler = Diffusion1dHandler()
        # 2D shape would normally go to diffusion_2d_cond, but the
        # handler should still produce a sensible 1D-flattened result.
        problem = ProblemContract(problem_id="tiny_2d", design_shape=(8, 8), n_conds=0)
        model = handler.construct(denoising.Unet1D, latent_dim=32, problem=problem)
        out = handler.forward(model, batch_size=2, latent_dim=32, problem=problem)
        # 8*8 = 64 flattened seq_length
        assert out.shape == (2, _UNET1D_CHANNELS, 64)

    def test_family_check_passes_on_real_unet1d(self) -> None:
        denoising = pytest.importorskip("denoising_diffusion_pytorch")
        handler = Diffusion1dHandler()
        model = handler.construct(denoising.Unet1D, latent_dim=32, problem=_BEAMS2D)
        ok, detail, extras = handler.family_check(model)
        assert ok is True
        assert extras["sinusoidal_modules"]
        assert (
            "sinusoidal" in detail.lower()
            or "denoising" in detail.lower()
            or "diffusion" in detail.lower()
        )

    def test_family_check_fails_on_diffusers_unet(self) -> None:
        """The other diffusion variant -- diffusers' UNet2DConditionModel
        -- has its own time-embedding (``Timesteps``, NOT
        ``SinusoidalPosEmb``). family_check distinguishes the two
        cleanly, so dispatcher misroutes surface immediately at the
        handler level.
        """
        from diffusers import (
            UNet2DConditionModel,  # pyright: ignore[reportPrivateImportUsage]
        )

        # Build the diffusers UNet via construct_model so it's a real
        # one, not a stub. (The 10 canonical kwargs run on it cleanly.)
        diffusers_unet = construct_model(
            UNet2DConditionModel,
            latent_dim=32,
            problem=_BEAMS2D,
            family="diffusion",
        )
        ok, _detail, extras = Diffusion1dHandler().family_check(diffusers_unet)
        assert ok is False
        assert extras["sinusoidal_modules"] == []


@pytest.mark.unit
def test_diffusion_1d_real_source_passes_under_diffusion_1d_handler(
    diffusion_1d_path: Path,
) -> None:
    """The canonical diffusion_1d source builds + runs + family-checks
    cleanly. Mirrors the live-engiopt integration tests for the other
    PR 7+ handlers.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST
    from benchmarks.shared.contract_validator import _import_candidate

    mod = _import_candidate(diffusion_1d_path)
    contract = ALGORITHM_MANIFEST["diffusion_1d"]
    handler = get_handler(contract)
    assert isinstance(handler, Diffusion1dHandler)

    cls = getattr(mod, contract.class_names[contract.primary_model_type])
    # Small 1D problem (e.g., power_electronics-style).
    problem = ProblemContract(problem_id="tiny_1d", design_shape=(64,), n_conds=0)
    model = handler.construct(cls, latent_dim=32, problem=problem)
    model.eval()

    ok, _detail, _extras = handler.family_check(model)
    assert ok

    out = handler.forward(model, batch_size=2, latent_dim=32, problem=problem)
    assert out.shape == (2, _UNET1D_CHANNELS, 64)


# ---------------------------------------------------------------------------
# Layer 1i: _center_crop_to_design_shape (PR 7a)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCenterCropToDesignShape:
    """``_center_crop_to_design_shape`` mirrors what
    ``evaluate_cgan_cnn_3d.py:104-109`` does to bridge architectures
    that emit a fixed spatial volume larger than the problem's native
    shape.
    """

    def test_noop_when_output_matches_design_shape(self) -> None:
        # cgan_cnn_2d's architecture is purpose-built to output (50, 100)
        # for beams2d. The crop should be a no-op (same tensor returned).
        out = th.zeros(2, 1, 50, 100)
        cropped = _center_crop_to_design_shape(out, (50, 100))
        assert cropped.shape == out.shape
        # No-op should return the same tensor object (or an equivalent view).
        assert th.equal(cropped, out)

    def test_crops_64_cubed_to_51_cubed_like_engiopt_eval(self) -> None:
        # The canonical cgan_cnn_3d case: 64^3 -> 51^3 with the same
        # crop_start = (64 - 51) // 2 = 6 that evaluate_cgan_cnn_3d.py
        # uses. Use a sentinel marker at the expected center to verify
        # the crop indices.
        out = th.zeros(2, 1, 64, 64, 64)
        # Plant a marker at (32, 32, 32) -- the center of the 64-volume,
        # which after crop with start=6, end=57 should land at
        # (32 - 6, 32 - 6, 32 - 6) = (26, 26, 26) in the 51-volume.
        out[:, 0, 32, 32, 32] = 42.0
        cropped = _center_crop_to_design_shape(out, (51, 51, 51))
        assert cropped.shape == (2, 1, 51, 51, 51)
        assert cropped[:, 0, 26, 26, 26].tolist() == [42.0, 42.0]

    def test_2d_center_crop(self) -> None:
        # 64x64 cropped to 50x50 -> crop_start = (64 - 50) // 2 = 7.
        out = th.zeros(2, 1, 64, 64)
        out[:, 0, 32, 32] = 1.0
        cropped = _center_crop_to_design_shape(out, (50, 50))
        assert cropped.shape == (2, 1, 50, 50)
        # Marker at (32, 32) of the source lands at (32 - 7, 32 - 7) = (25, 25).
        assert cropped[:, 0, 25, 25].tolist() == [1.0, 1.0]

    def test_unequal_per_axis_crop(self) -> None:
        # Real beams2d shape (50, 100): the helper should crop each
        # axis independently.
        out = th.zeros(1, 1, 64, 128)
        cropped = _center_crop_to_design_shape(out, (50, 100))
        assert cropped.shape == (1, 1, 50, 100)

    def test_raises_when_output_smaller_than_target(self) -> None:
        # The helper only crops -- upsampling is a separate concern.
        # A model that emits a (32, 32) output paired with a problem
        # whose design_shape is (50, 100) should fail loudly.
        out = th.zeros(1, 1, 32, 32)
        with pytest.raises(ValueError, match="smaller than the target"):
            _center_crop_to_design_shape(out, (50, 100))


@pytest.mark.unit
class TestCGanCnnHandlerCenterCrop:
    """``CGanCnnHandler.forward`` now applies the center-crop in-line.

    Behaviour-preserving for cgan_cnn_2d (the toy generator's output
    already matches problem.design_shape, so the crop is a no-op) and
    enables cgan_cnn_3d's 64^3 output to land at the problem's
    (51, 51, 51) shape.
    """

    def test_2d_path_unchanged_by_crop(self) -> None:
        # The toy cgan_cnn-shaped Generator produces (B, 1, 50, 100)
        # for the beams2d shape -- the crop is a no-op, exactly the
        # same forward output as PR 4.
        handler = CGanCnnHandler()
        model = handler.construct(_ToyCGanCnnGenerator, latent_dim=32, problem=_BEAMS2D)
        model.eval()
        out = handler.forward(model, batch_size=2, latent_dim=32, problem=_BEAMS2D)
        assert out.shape == (2, 1, 50, 100)


@pytest.mark.unit
def test_cgan_cnn_3d_real_source_passes_handler_under_center_crop() -> None:
    """The canonical cgan_cnn_3d Generator3D, paired with
    heatconduction3d, now produces an output shape that matches
    ``problem.design_shape`` after the center-crop. Without the crop
    (PR 4's CGanCnnHandler) the output would be (B, 1, 64, 64, 64)
    instead of (B, 1, 51, 51, 51).

    This is the lower-level counterpart of
    ``test_engiopt_cgan_cnn_3d_passes_symbol_signature_artifact``
    -- it exercises ``CGanCnnHandler.forward`` directly without
    going through the full validator pipeline.
    """
    engiopt_cgan_3d = pytest.importorskip("engiopt.generators.cgan_cnn_3d.cgan_cnn_3d")
    heatconduction3d = ProblemContract(
        problem_id="heatconduction3d", design_shape=(51, 51, 51), n_conds=2
    )
    handler = CGanCnnHandler()
    model = handler.construct(
        engiopt_cgan_3d.Generator3D, latent_dim=32, problem=heatconduction3d
    )
    out = handler.forward(model, batch_size=2, latent_dim=32, problem=heatconduction3d)
    assert out.shape == (2, 1, 51, 51, 51)
    # numel matches the validator's downstream output-shape assertion
    # (the whole point of the crop).
    assert out.numel() == 2 * 51 * 51 * 51
