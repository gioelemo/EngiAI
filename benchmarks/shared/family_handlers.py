"""Per-family construction + forward-pass handlers for the validator.

The validator's "does the candidate's primary model build, run, and
return the right shape?" check is family-specific in three ways:

1. **Constructor signature** -- conditional families (cgan) take an
   ``n_conds`` kwarg; unconditional ones (gan) don't.
2. **Latent input shape** -- CNN architectures expect a spatial latent
   ``z`` like ``(B, L, 1, 1)``; MLP architectures expect a flat
   ``(B, L)``.
3. **Forward args** -- conditional families call ``model(z, c)``;
   unconditional ones call ``model(z)``.

A :class:`FamilyHandler` captures those three rules per
(family, architecture) combo. The validator delegates construction +
forward to the handler returned by :func:`get_handler`; the
output-shape check (reshape into ``problem.design_shape``) stays in the
validator because it's the same for every family.

Handler inventory -- every engiopt algorithm in
:data:`ALGORITHM_MANIFEST` is covered:

* :class:`CGanCnnHandler` -- cgan_cnn_2d, cgan_cnn_3d. The 3D output
  is center-cropped to ``problem.design_shape`` to bridge
  Generator3D's fixed 64^3 emission, plus a ``primary_checkpoint_key``
  override for the engiopt-side state_dict-key divergence.
* :class:`GanMlpHandler` -- gan_2d, gan_1d. The 1D variant's
  Generator additionally takes a ``design_normalizer`` kwarg,
  auto-detected and injected as a :class:`_DummyNormalizer` by
  :func:`construct_model`.
* :class:`DiffusionHandler` -- diffusion_2d_cond. UNet denoiser from
  the ``diffusers`` library.
* :class:`VqganHandler` -- vqgan. VQ-VAE-style codebook +
  encoder/decoder from engiopt's own ``VQGAN`` class.
* :class:`CGanMlpHandler` -- cgan_2d, cgan_1d. The 1D variant's
  Generator additionally takes ``design_normalizer`` +
  ``conds_normalizer`` kwargs -- same auto-detect path as gan_1d.
* :class:`GanCnnHandler` -- gan_cnn_2d. Unconditional CNN -- same
  construct signature as GanMlp but spatial ``(B, L, 1, 1)`` z.
* :class:`VaeHandler` -- cgan_vae. Generator3D from the 3-net VAE
  bundle; cgan-shaped constructor and a center-crop on the hardcoded
  64^3 output (same trick as CGanCnnHandler for cgan_cnn_3d).
* :class:`GanBezierHandler` -- gan_bezier. Bezier-parametric
  Generator with a fundamentally different shape than the other gans:
  no ``design_shape``, 4 bezier-specific construction kwargs (auto-
  detected via ``n_control_points`` in the gan branch of
  :func:`construct_model`), ``(c, z)`` forward signature, and a
  6-tuple output we unwrap to the data-points tensor.
* :class:`PixelCnnHandler` -- pixel_cnn_pp_2d. PixelCNN++
  autoregressive model with the distinctive ``DownShifted*`` masked
  convolutions. Forward returns mixture-of-logistics distribution
  parameters, NOT a sampled image (sampling is autoregressive and
  algorithm-specific). 2D-only.
* :class:`Diffusion1dHandler` -- diffusion_1d. ``Unet1D`` from
  ``denoising_diffusion_pytorch`` -- a separate library from the
  ``diffusers`` UNet :class:`DiffusionHandler` wraps. 2-kwarg
  constructor (``dim``, ``channels``), ``(x, time)`` forward signature
  with ``x`` shaped ``(B, 1, prod(design_shape))``.

``cgan_bezier`` is the one engiopt algorithm with no handler: it is
intentionally excluded from :data:`ALGORITHM_MANIFEST`. Before EngiOpt
PR #75 it shipped without an ``evaluate_cgan_bezier.py`` companion, so the
old discovery filter never saw it; it is now in engiopt's
``BUILTIN_GENERATORS``, but ``algorithm_contracts._FAMILY`` leaves it out
on purpose, so its contract is skipped. It would reuse the cgan branch
with a bezier detour analogous to :class:`GanBezierHandler` if a handler
and a ``_FAMILY`` row were added together.
"""

from __future__ import annotations

import abc
import inspect
from typing import Any

import torch as th
from torch import nn

from benchmarks.shared.algorithm_contracts import AlgorithmContract
from benchmarks.shared.problem_contracts import ProblemContract

# ---------------------------------------------------------------------------
# Family-aware construction
# ---------------------------------------------------------------------------


# Families whose constructor takes an ``n_conds`` kwarg (i.e. conditional
# models). Single source of truth for "does this family receive
# n_conds?" -- consumed by :func:`construct_model` for dispatch AND by
# :func:`benchmarks.shared.contract_validator.check_signature`'s
# success-message conditional. Today: ``cgan`` (Generator takes
# n_conds) and ``vae`` (cgan_vae's Generator3D takes n_conds with the
# same ``(latent_dim, n_conds, design_shape)`` signature, so it shares
# the cgan branch in :func:`construct_model`).
CONDITIONAL_FAMILIES: frozenset[str] = frozenset({"cgan", "vae"})


def family_uses_n_conds(family: str) -> bool:
    """True iff the family's canonical constructor takes ``n_conds``.

    Membership test against :data:`CONDITIONAL_FAMILIES`. Exposed as a
    function so callers don't have to import the frozenset directly --
    keeps the conditional-family knowledge encapsulated.
    """
    return family in CONDITIONAL_FAMILIES


# Engiopt's canonical upsampled input size for the VQGAN Stage-1
# autoencoder (see ``engiopt/generators/vqgan/vqgan.py`` Args ``image_size``
# default). Shared by :func:`construct_model`'s vqgan branch (which
# uses it for ``encoder_start_resolution`` and to derive
# ``decoder_start_resolution``) and :class:`VqganHandler.forward`
# (which feeds ``(B, 1, image_size, image_size)`` noise into the
# model). Centralising the value here means a future engiopt-side
# bump (e.g. to 64 for a lower-res variant) is a one-line change;
# previously the same literal lived in two places with only a
# docstring warning to keep them in sync.
_VQGAN_IMAGE_SIZE = 128


# Canonical engiopt defaults for the bezier family. Shared by
# :func:`construct_model`'s bezier branch and :class:`GanBezierHandler`'s
# forward (which needs ``noise_dim`` to shape z). Values match the
# ``Args`` dataclass defaults in
# ``engiopt/generators/gan_bezier/gan_bezier.py``
# (``noise_dim=10``, ``bezier_control_pts=32``). ``n_data_points`` is
# not a training arg in engiopt -- it's derived from
# ``problem.design_space["coords"].shape[1]``; 192 is the UIUC airfoil
# canonical discretization, the only problem engiopt pairs bezier
# algorithms with today.
_BEZIER_NOISE_DIM = 10
_BEZIER_N_CONTROL_POINTS = 32
_BEZIER_N_DATA_POINTS = 192


# Canonical engiopt defaults for the pixelcnn family. Match the
# ``Args`` dataclass defaults in
# ``engiopt/generators/pixel_cnn_pp_2d/pixel_cnn_pp_2d.py``. Shared by
# :func:`construct_model`'s pixelcnn branch.
_PIXELCNN_NR_RESNET = 5
_PIXELCNN_NR_FILTERS = 160
_PIXELCNN_NR_LOGISTIC_MIX = 10
_PIXELCNN_RESNET_NONLINEARITY = "concat_elu"
_PIXELCNN_DROPOUT_P = 0.5


# Canonical engiopt defaults for the ``denoising_diffusion_pytorch``
# Unet1D variant. Match the ``Args`` dataclass defaults in
# ``engiopt/generators/diffusion_1d/diffusion_1d.py``. Shared by
# :func:`construct_model`'s diffusion branch (Unet1D arm) and
# :class:`Diffusion1dHandler.forward`.
_UNET1D_DIM = 32
_UNET1D_CHANNELS = 1


class _DummyNormalizer:
    """Duck-typed stand-in for engiopt's per-algo ``Normalizer`` class.

    engiopt's gan_1d / cgan_1d (and the bezier variants) define a
    plain Python ``Normalizer`` class locally inside each training file
    -- it's NOT an ``nn.Module``, just a thin wrapper around min/max
    tensors that exposes ``.normalize()`` / ``.denormalize()``. The
    Generator stores it as a plain attribute and calls those methods
    in its ``forward``; nothing else.

    The validator needs to construct a Generator without access to the
    training dataset (no real min/max). We instantiate this duck-typed
    stand-in with ``min=zeros``, ``max=ones``, ``eps=1e-7`` -- the
    normalize/denormalize math collapses to ``x / (1 + eps)`` and
    ``x * (1 + eps)`` respectively, which preserves shape (the
    validator's only structural requirement) without altering values
    meaningfully.

    Why not ``nn.Module``: engiopt's class isn't one either, and the
    Generator wires it in as ``self.design_normalizer = ...`` (plain
    attribute, not via ``add_module``). A subclass of ``nn.Module``
    would silently change the model's state_dict (the buffers would
    appear under ``design_normalizer.min_val`` etc.), breaking the
    check_checkpoint round-trip.

    Why ``_`` prefix: this is a contract-validation helper, not part
    of the family-handler API. Candidates produced by an agent should
    never see this class.
    """

    def __init__(
        self,
        min_val: th.Tensor,
        max_val: th.Tensor,
        eps: float = 1e-7,
    ):
        self.min_val = min_val
        self.max_val = max_val
        self.eps = eps

    def normalize(self, x: th.Tensor) -> th.Tensor:
        return (x - self.min_val) / (self.max_val - self.min_val + self.eps)

    def denormalize(self, x: th.Tensor) -> th.Tensor:
        return x * (self.max_val - self.min_val + self.eps) + self.min_val


def _make_dummy_normalizer(shape: tuple[int, ...]) -> _DummyNormalizer:
    """Build a :class:`_DummyNormalizer` shaped to broadcast over ``shape``.

    Used by :func:`construct_model` when a candidate's Generator
    declares a ``design_normalizer`` or ``conds_normalizer`` kwarg. The
    shape just has to broadcast cleanly with the data the Generator
    feeds through ``.normalize()`` / ``.denormalize()``; ``zeros``/``ones``
    tensors of the right shape do that for both per-element (design)
    and per-condition (conds) normalization.
    """
    return _DummyNormalizer(min_val=th.zeros(shape), max_val=th.ones(shape))


def _signature_takes(model_cls: type, kwarg: str) -> bool:
    """True if ``model_cls.__init__`` declares ``kwarg`` as a parameter.

    Used by :func:`construct_model` to detect the gan_1d / cgan_1d
    family of candidates whose Generators add ``design_normalizer`` /
    ``conds_normalizer`` to the canonical ``(latent_dim, [n_conds,]
    design_shape)`` signature. Candidates without those kwargs
    (gan_2d, cgan_2d, cgan_cnn_2d, etc.) fall through unchanged --
    no behaviour change for existing handlers.

    Returns ``False`` if introspection raises (e.g. C-extension class
    with no Python-level signature). Validator falls back to the
    canonical kwargs in that case; if the class actually needs the
    kwarg the constructor will raise a clear ``TypeError`` that
    :func:`check_signature` surfaces verbatim.
    """
    try:
        return kwarg in inspect.signature(model_cls).parameters
    except (ValueError, TypeError):
        return False


def construct_model(  # noqa: PLR0911 -- one return per family by design
    model_cls: type,
    *,
    latent_dim: int,
    problem: ProblemContract,
    family: str,
) -> nn.Module:
    """Instantiate ``model_cls`` with the family's canonical constructor kwargs.

    Dispatches on ``family`` ALONE -- not on the CNN/MLP axis the full
    :class:`FamilyHandler` cares about. The constructor signature is
    fixed per family across both architectural variants:

      * ``cgan`` family (cgan_cnn_2d, cgan_cnn_3d, cgan_2d, cgan_1d):
        ``(latent_dim, n_conds, design_shape)`` plus, for cgan_1d
        only, ``design_normalizer`` + ``conds_normalizer``. The
        normalizer kwargs are auto-detected via :func:`_signature_takes`
        and injected as :class:`_DummyNormalizer` instances -- no
        change for cgan_2d / cgan_cnn_* whose Generators don't
        declare them. (cgan_bezier would need 9+ extra kwargs on top,
        but it has no handler -- see the module docstring.)
      * ``vae`` family (cgan_vae -- Generator3D class): same signature
        as cgan, ``(latent_dim, n_conds, design_shape)``. Treated as a
        conditional family (member of :data:`CONDITIONAL_FAMILIES`) so
        the cgan branch handles it without a dedicated body.
      * ``gan`` family (gan_2d, gan_cnn_2d, gan_1d, gan_bezier):
        ``(latent_dim, design_shape)`` plus, for gan_1d only,
        ``design_normalizer`` (same auto-detect pattern). gan_bezier
        takes a different signature entirely via the ``n_control_points``
        bezier detour (see the gan branch below).
      * ``diffusion`` family. Two incompatible architectures behind
        one family label, gated by ``model_cls.__name__``:

          - ``diffusion_2d_cond`` -> ``UNet2DConditionModel`` from
            the ``diffusers`` library: 10 canonical engiopt kwargs
            (``sample_size``, ``in_channels=1``, ``out_channels=1``,
            ``cross_attention_dim=64``, ``block_out_channels``,
            ``down_block_types``, ``up_block_types``,
            ``layers_per_block=2``, ``transformer_layers_per_block=1``,
            ``encoder_hid_dim=problem.n_conds``,
            ``only_cross_attention``).
          - ``diffusion_1d`` -> ``Unet1D`` from
            ``denoising_diffusion_pytorch``: 2 kwargs
            (``dim=_UNET1D_DIM``, ``channels=_UNET1D_CHANNELS``) --
            matches engiopt's canonical ``Args`` defaults.

      * ``vqgan`` family (vqgan -- engiopt's own ``VQGAN`` class):
        the 13 canonical engiopt kwargs (``device=cpu``, ``is_c=False``,
        ``encoder_channels=(64, 64, 128, 128, 256)``,
        ``encoder_start_resolution=128``, ``encoder_attn_resolutions=(16,)``,
        ``encoder_num_res_blocks=2``, ``decoder_channels=(256, 128, 128, 64)``,
        ``decoder_start_resolution=16``, ``decoder_attn_resolutions=(16,)``,
        ``decoder_num_res_blocks=3``, ``image_channels=1``,
        ``latent_dim=16``, ``num_codebook_vectors=256``).
      * ``pixelcnn`` family (pixel_cnn_pp_2d -- engiopt's own
        ``PixelCNNpp`` class): 7 canonical engiopt kwargs
        (``nr_resnet=5``, ``nr_filters=160``, ``nr_logistic_mix=10``,
        ``resnet_nonlinearity="concat_elu"``, ``dropout_p=0.5``,
        ``input_channels=1``, ``nr_conditions=problem.n_conds``).

    Note on ``latent_dim``: ``cgan`` and ``gan`` families thread the
    caller's ``latent_dim`` into the constructor; ``diffusion`` and
    ``vqgan`` ignore it entirely. For ``diffusion``, the model
    architecture has no latent input. For ``vqgan``, the VQGAN
    class's ``latent_dim`` kwarg (codebook embedding dim) is fixed
    at 16 to honour engiopt's canonical Args default -- a candidate
    that uses a different value would deviate from the cross-file
    contract by construction. Callers that pass ``latent_dim=64``
    expecting to override either silently get the canonical value;
    this is intentional under the strict-engiopt contract.

    Used by :func:`check_signature` / :func:`check_checkpoint` (which only
    need the constructor signature, not the full forward shape) AND by
    each :class:`FamilyHandler`'s own ``construct`` (so there's one
    source of truth -- a future tightening of the cgan-family kwargs
    updates here and the handlers track automatically).

    Any family not listed above falls through to
    ``NotImplementedError`` instead of silently picking up the cgan
    kwargs and producing a misleading TypeError. The cgan_bezier
    variant (conditional bezier) is the only known
    not-yet-supported case today.
    """
    if family_uses_n_conds(family):
        kwargs: dict[str, Any] = {
            "latent_dim": latent_dim,
            "n_conds": problem.n_conds,
            "design_shape": problem.design_shape,
        }
        # cgan_1d declares extra ``design_normalizer`` /
        # ``conds_normalizer`` kwargs on top of the canonical cgan
        # signature. Detect via ``_signature_takes`` and inject
        # :class:`_DummyNormalizer` instances -- zero-touch for
        # cgan_2d / cgan_cnn_* whose constructors don't have those
        # kwargs. The unconditional gan_1d takes the gan branch
        # below, not this one.
        if _signature_takes(model_cls, "design_normalizer"):
            kwargs["design_normalizer"] = _make_dummy_normalizer(problem.design_shape)
        if _signature_takes(model_cls, "conds_normalizer"):
            kwargs["conds_normalizer"] = _make_dummy_normalizer((problem.n_conds,))
        return model_cls(**kwargs)
    if family == "gan":
        # Bezier detour: gan_bezier's Generator does NOT take
        # ``design_shape`` (it's only on the Discriminator), and it
        # adds 4 required bezier-specific kwargs. We detect via
        # ``n_control_points`` -- a marker present in bezier
        # constructors only -- and switch to the bezier kwarg set.
        # See :data:`_BEZIER_NOISE_DIM` etc. for the canonical values.
        # (cgan_bezier would take the cgan branch above with an
        # analogous detour, but it has no handler -- see the module
        # docstring for why.)
        if _signature_takes(model_cls, "n_control_points"):
            return model_cls(
                latent_dim=latent_dim,
                noise_dim=_BEZIER_NOISE_DIM,
                n_control_points=_BEZIER_N_CONTROL_POINTS,
                n_data_points=_BEZIER_N_DATA_POINTS,
                design_scalars_normalizer=_make_dummy_normalizer((1,)),
            )
        kwargs = {
            "latent_dim": latent_dim,
            "design_shape": problem.design_shape,
        }
        # gan_1d declares an extra ``design_normalizer`` kwarg.
        # Auto-detect as in the cgan branch above.
        if _signature_takes(model_cls, "design_normalizer"):
            kwargs["design_normalizer"] = _make_dummy_normalizer(problem.design_shape)
        return model_cls(**kwargs)
    if family == "vqgan":
        # The VQGAN class from ``engiopt/generators/vqgan/vqgan.py``. The
        # primary model_type for this algorithm is ``"vqgan"`` (the
        # unconditional Stage-1 VQGAN), built with
        # ``is_c=False`` -- the conditional ``CVQGAN`` would be a
        # second call with ``is_c=True``.
        #
        # The ``latent_dim`` parameter the caller passes is IGNORED
        # for vqgan: engiopt's VQGAN exposes its own ``latent_dim``
        # kwarg (the codebook embedding dim), and the strict-engiopt
        # contract pins it at the Args default of 16. See the
        # ``construct_model`` docstring's "Note on latent_dim" for
        # the broader rationale.
        #
        # Engiopt-canonical kwargs from ``vqgan.py`` (Args
        # defaults). image_size=128 is engiopt's canonical upsampled
        # input size; engiopt's evaluator resizes the VQGAN's
        # ``(B, 1, 128, 128)`` output back to ``problem.design_shape``
        # (``VQGANGenerator._sample`` in
        # ``engiopt/generators/vqgan/adapter.py``). latent_size mirrors
        # engiopt's own formula at ``vqgan.py``:
        # ``image_size // 2 ** (len(encoder_channels) - 2)``. The
        # ``len - 2`` is structural -- the encoder loops over
        # ``len(channels) - 1`` stage transitions but skips the
        # downsample on the last (bottom) stage (see
        # ``vqgan.py``: ``if i != len(channels) - 2``), so the
        # spatial halvings count is ``len(channels) - 2``. With the
        # 5-entry default that's 3 halvings -> 128 // 8 = 16.
        encoder_channels: tuple[int, ...] = (64, 64, 128, 128, 256)
        image_size = _VQGAN_IMAGE_SIZE
        latent_size = image_size // (2 ** (len(encoder_channels) - 2))
        return model_cls(
            device=th.device("cpu"),
            is_c=False,
            encoder_channels=encoder_channels,
            encoder_start_resolution=image_size,
            encoder_attn_resolutions=(16,),
            encoder_num_res_blocks=2,
            decoder_channels=(256, 128, 128, 64),
            decoder_start_resolution=latent_size,
            decoder_attn_resolutions=(16,),
            decoder_num_res_blocks=3,
            image_channels=1,
            latent_dim=16,
            num_codebook_vectors=256,
        )
    if family == "diffusion":
        # The diffusion family has multiple architectures with
        # incompatible constructors:
        #
        # * ``diffusion_2d_cond`` uses ``UNet2DConditionModel`` from
        #   the ``diffusers`` library (the 10 kwargs below).
        # * ``diffusion_1d`` uses ``Unet1D`` from
        #   ``denoising_diffusion_pytorch`` (a 2-kwarg API).
        #
        # Gate by the class name. An unrecognised class raises the
        # same clean NotImplementedError the unknown-family branch
        # raises, instead of calling kwargs on the wrong class and
        # producing a misleading TypeError. ``latent_dim`` is unused
        # in either branch -- diffusion doesn't take a latent input.
        if model_cls.__name__ == "Unet1D":
            return model_cls(
                dim=_UNET1D_DIM,
                channels=_UNET1D_CHANNELS,
            )
        if model_cls.__name__ != "UNet2DConditionModel":
            msg = (
                f"construct_model: family='diffusion' supports "
                f"``UNet2DConditionModel`` (diffusers) and ``Unet1D`` "
                f"(denoising_diffusion_pytorch); got {model_cls.__name__!r}."
            )
            raise NotImplementedError(msg)
        return model_cls(
            sample_size=problem.design_shape,
            in_channels=1,
            out_channels=1,
            cross_attention_dim=64,
            block_out_channels=(32, 64, 128, 256),
            down_block_types=(
                "CrossAttnDownBlock2D",
                "CrossAttnDownBlock2D",
                "CrossAttnDownBlock2D",
                "DownBlock2D",
            ),
            up_block_types=(
                "UpBlock2D",
                "CrossAttnUpBlock2D",
                "CrossAttnUpBlock2D",
                "CrossAttnUpBlock2D",
            ),
            layers_per_block=2,
            transformer_layers_per_block=1,
            encoder_hid_dim=problem.n_conds,
            only_cross_attention=True,
        )
    if family == "pixelcnn":
        # PixelCNN++ (engiopt-local ``PixelCNNpp`` class). 5 required
        # kwargs + ``input_channels`` (fixed at 1 to match engiopt's
        # instantiation at pixel_cnn_pp_2d.py) +
        # ``nr_conditions=problem.n_conds`` (the only kwarg that varies
        # by problem). All non-conditional kwargs come from the
        # canonical engiopt ``Args`` defaults.
        return model_cls(
            nr_resnet=_PIXELCNN_NR_RESNET,
            nr_filters=_PIXELCNN_NR_FILTERS,
            nr_logistic_mix=_PIXELCNN_NR_LOGISTIC_MIX,
            resnet_nonlinearity=_PIXELCNN_RESNET_NONLINEARITY,
            dropout_p=_PIXELCNN_DROPOUT_P,
            input_channels=1,
            nr_conditions=problem.n_conds,
        )
    msg = (
        f"construct_model: unknown family {family!r}. Expected one of "
        "cgan, vae, gan, diffusion, vqgan, pixelcnn. This points to a bad "
        "family field in ALGORITHM_MANIFEST, or a new engiopt family that "
        "needs a branch added here."
    )
    raise NotImplementedError(msg)


# ---------------------------------------------------------------------------
# Shape utilities
# ---------------------------------------------------------------------------


def _center_crop_to_design_shape(
    out: th.Tensor, design_shape: tuple[int, ...]
) -> th.Tensor:
    """Center-crop ``out``'s trailing dims down to ``design_shape``.

    Handles the case where a generator's architecture outputs a
    spatial volume LARGER than the problem's native shape -- e.g.
    ``cgan_cnn_3d``'s Generator3D always emits a ``64 x 64 x 64``
    volume, and engiopt's evaluator (``center_crop_3d`` in
    ``engiopt/generators/cgan_cnn_3d/adapter.py``) center-crops it to
    the actual problem shape ``(51, 51, 51)``, starting each axis at
    ``(64 - 51) // 2``. We mirror that crop here so the validator's
    numel-based output-shape check passes.

    No-op when ``out``'s trailing dims already equal ``design_shape``
    (the common case for cgan_cnn_2d, whose architecture is
    purpose-built for the problem shape).

    Raises:
        ValueError: if any trailing dim is *smaller* than the target
            (upsampling would be a separate concern, not crop).
    """
    spatial = tuple(out.shape[-len(design_shape) :])
    if spatial == design_shape:
        return out
    deltas = tuple(s - d for s, d in zip(spatial, design_shape, strict=True))
    if any(d < 0 for d in deltas):
        msg = (
            f"_center_crop_to_design_shape: output spatial shape "
            f"{spatial} has at least one dim smaller than the target "
            f"design_shape {design_shape}; would require upsampling, "
            "not crop."
        )
        raise ValueError(msg)
    # Build slices: (slice(None),) * (out.ndim - len(design_shape))
    # keeps batch/channel dims, then center-crop each spatial dim.
    starts = tuple(d // 2 for d in deltas)
    spatial_slices = tuple(
        slice(start, start + target)
        for start, target in zip(starts, design_shape, strict=True)
    )
    leading = (slice(None),) * (out.ndim - len(design_shape))
    return out[leading + spatial_slices]


# Conv / ConvTranspose layer types every CNN handler's ``family_check``
# inspects to confirm the generator actually has a convolutional core.
# Centralised so adding e.g. ``nn.LazyConv2d`` is a one-line change that
# both CGan and Gan CNN handlers pick up automatically.
_CONV_TYPES: tuple[type, ...] = (
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class FamilyHandler(abc.ABC):
    """Three rules the validator needs to test one (family, architecture) combo.

    Each handler is stateless and reusable across algorithms that share
    the same shape conventions (``CGanCnnHandler`` is reused for
    cgan_cnn_2d AND cgan_cnn_3d, etc.). Concrete handlers must
    implement all three methods.
    """

    @abc.abstractmethod
    def construct(
        self,
        model_cls: type,
        *,
        latent_dim: int,
        problem: ProblemContract,
    ) -> nn.Module:
        """Instantiate ``model_cls`` with the family's canonical kwargs.

        Raises whatever exception ``model_cls(...)`` raises so the
        validator can report the failure verbatim.
        """

    @abc.abstractmethod
    def forward(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        latent_dim: int,
        problem: ProblemContract,
    ) -> th.Tensor:
        """Run ``model`` on a freshly-randomised input batch.

        Returns the raw output tensor (the validator handles
        non-Tensor returns and the family-agnostic output-shape
        assertion).
        """

    @abc.abstractmethod
    def family_check(self, model: nn.Module) -> tuple[bool, str, dict[str, Any]]:
        """Verify the architecture matches the family's expectations.

        Returns ``(ok, detail, extras)``. ``extras`` is merged into
        the validator's structured result dict (e.g. ``{"conv_layers":
        [...]}`` for the CNN handler).
        """


# ---------------------------------------------------------------------------
# Conditional GAN, CNN architecture (cgan_cnn_2d, cgan_cnn_3d)
# ---------------------------------------------------------------------------


class CGanCnnHandler(FamilyHandler):
    """Conditional GAN with a convolutional generator.

    Constructor: ``Generator(latent_dim, n_conds, design_shape)``.
    Latent ``z`` is spatial: ``(B, L, 1, ...)`` with trailing ones
    matching ``problem.design_shape``'s rank (so 2D problems get
    ``(B, L, 1, 1)``, 3D problems get ``(B, L, 1, 1, 1)``).
    Conditioning ``c`` is shaped the same way: ``(B, N, 1, ...)``.
    Forward call: ``model(z, c)``.
    Family invariant: at least one ``Conv2d`` / ``ConvTranspose2d`` /
    ``Conv3d`` / ``ConvTranspose3d`` layer (a pure-MLP generator would
    not be the CNN family; this is a real failure mode observed on
    cgan_cnn_2d, where a generator with no convolutional layers slips
    through unless this invariant is enforced).
    """

    def construct(
        self,
        model_cls: type,
        *,
        latent_dim: int,
        problem: ProblemContract,
    ) -> nn.Module:
        return construct_model(
            model_cls, latent_dim=latent_dim, problem=problem, family="cgan"
        )

    def forward(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        latent_dim: int,
        problem: ProblemContract,
    ) -> th.Tensor:
        # Trailing ones match the problem's spatial rank so 3D problems
        # work without a code change. design_shape is (H, W) -> z is
        # (B, L, 1, 1); design_shape is (D, H, W) -> z is (B, L, 1, 1, 1).
        trailing_ones = (1,) * len(problem.design_shape)
        z = th.randn((batch_size, latent_dim, *trailing_ones))
        c = th.randn((batch_size, problem.n_conds, *trailing_ones))
        with th.no_grad():
            out = model(z, c)
        # Some cgan_cnn architectures emit a spatial volume larger than
        # the problem's native shape and rely on engiopt's evaluator to
        # crop. cgan_cnn_3d's Generator3D is the canonical case -- its
        # adapter's ``center_crop_3d`` center-crops 64^3 to
        # heatconduction3d's (51, 51, 51). We
        # mirror that crop here when (and only when) it's safe to:
        # the output must be a Tensor AND every spatial dim must
        # already be >= the target. Both gates exist so the existing
        # failure-mode diagnostics flow through downstream:
        # - non-Tensor returns -> validator's "returned <type>" branch
        # - spatial dim too small -> validator's "not reshapeable" branch
        # (rather than crashing in the crop helper with messages the
        # validator can't pretty-print).
        if isinstance(out, th.Tensor):
            spatial = tuple(out.shape[-len(problem.design_shape) :])
            if all(s >= d for s, d in zip(spatial, problem.design_shape, strict=True)):
                out = _center_crop_to_design_shape(out, problem.design_shape)
        return out

    def family_check(self, model: nn.Module) -> tuple[bool, str, dict[str, Any]]:
        conv_layers = [
            type(m).__name__ for m in model.modules() if isinstance(m, _CONV_TYPES)
        ]
        if conv_layers:
            return (
                True,
                f"convolutional generator ({len(conv_layers)} conv layer(s))",
                {"conv_layers": conv_layers},
            )
        return (
            False,
            "generator has no Conv* layers -- looks like an MLP, not the "
            "convolutional cGAN-CNN family. The eval companion and the "
            "discriminator expect a spatial (image) generator.",
            {"conv_layers": []},
        )


# ---------------------------------------------------------------------------
# Conditional GAN, MLP architecture (cgan_2d, cgan_1d, cgan_bezier)
# ---------------------------------------------------------------------------


class CGanMlpHandler(FamilyHandler):
    """Conditional GAN with a fully-connected (MLP) generator.

    Constructor: ``Generator(latent_dim, n_conds, design_shape)`` --
    same as :class:`CGanCnnHandler`, threaded through
    :func:`construct_model` with ``family="cgan"``.

    Latent ``z`` is flat: ``(B, L)``; conditions ``c`` are flat:
    ``(B, N)``. engiopt's adapter samples with
    ``th.randn((B, latent_dim))`` + the per-condition tensor (see
    ``CGAN2D._sample`` in ``engiopt/generators/cgan_2d/adapter.py``);
    cgan_2d's ``Generator.forward`` (``cgan_2d.py``) concatenates them
    along ``dim=-1`` and runs an MLP, then ``view`` s the output back
    into ``(B, *design_shape)``.

    Family invariant: at least one ``nn.Linear`` layer (a pure-Conv
    generator would expect spatial ``z`` and crash on the flat input
    -- the wrong family for this handler, same logic as
    :class:`GanMlpHandler`).
    """

    def construct(
        self,
        model_cls: type,
        *,
        latent_dim: int,
        problem: ProblemContract,
    ) -> nn.Module:
        return construct_model(
            model_cls, latent_dim=latent_dim, problem=problem, family="cgan"
        )

    def forward(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        latent_dim: int,
        problem: ProblemContract,
    ) -> th.Tensor:
        z = th.randn((batch_size, latent_dim))
        c = th.randn((batch_size, problem.n_conds))
        with th.no_grad():
            return model(z, c)

    def family_check(self, model: nn.Module) -> tuple[bool, str, dict[str, Any]]:
        linear_layers = [
            type(m).__name__ for m in model.modules() if isinstance(m, nn.Linear)
        ]
        if linear_layers:
            return (
                True,
                f"MLP conditional generator ({len(linear_layers)} Linear layer(s))",
                {"linear_layers": linear_layers},
            )
        return (
            False,
            "generator has no nn.Linear layers -- looks like a pure-Conv "
            "network, not the MLP cGAN family. A spatial-z generator would "
            "fail forward on the flat (B, L)+(B, N) probe this handler runs.",
            {"linear_layers": []},
        )


# ---------------------------------------------------------------------------
# Unconditional GAN, CNN architecture (gan_cnn_2d)
# ---------------------------------------------------------------------------


class GanCnnHandler(FamilyHandler):
    """Unconditional GAN with a convolutional generator.

    Constructor: ``Generator(latent_dim, design_shape)`` -- same as
    :class:`GanMlpHandler`, threaded through :func:`construct_model`
    with ``family="gan"``.

    Latent ``z`` is spatial: ``(B, L, 1, ...)`` with trailing ones
    matching ``problem.design_shape``'s rank (engiopt's adapter uses
    ``th.randn((B, latent_dim, 1, 1))`` for 2D problems; see
    ``GANCNN2D._sample`` in ``engiopt/generators/gan_cnn_2d/adapter.py``).
    Forward is single-arg: ``model(z)`` -- no conditioning.

    Family invariant: at least one ``Conv2d`` / ``ConvTranspose2d`` /
    ``Conv3d`` / ``ConvTranspose3d`` layer -- same definition as
    :class:`CGanCnnHandler`; a pure-MLP generator would not be the
    CNN family.
    """

    def construct(
        self,
        model_cls: type,
        *,
        latent_dim: int,
        problem: ProblemContract,
    ) -> nn.Module:
        return construct_model(
            model_cls, latent_dim=latent_dim, problem=problem, family="gan"
        )

    def forward(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        latent_dim: int,
        problem: ProblemContract,
    ) -> th.Tensor:
        # Trailing ones match the problem's spatial rank, same pattern
        # as CGanCnnHandler. Unconditional, so no ``c``.
        trailing_ones = (1,) * len(problem.design_shape)
        z = th.randn((batch_size, latent_dim, *trailing_ones))
        with th.no_grad():
            return model(z)

    def family_check(self, model: nn.Module) -> tuple[bool, str, dict[str, Any]]:
        conv_layers = [
            type(m).__name__ for m in model.modules() if isinstance(m, _CONV_TYPES)
        ]
        if conv_layers:
            return (
                True,
                f"convolutional unconditional generator ({len(conv_layers)} conv layer(s))",
                {"conv_layers": conv_layers},
            )
        return (
            False,
            "generator has no Conv* layers -- looks like an MLP, not the "
            "convolutional unconditional GAN family. The eval companion "
            "expects a spatial (image) generator.",
            {"conv_layers": []},
        )


# ---------------------------------------------------------------------------
# Unconditional GAN, MLP architecture (gan_2d, gan_1d, gan_bezier)
# ---------------------------------------------------------------------------


class GanMlpHandler(FamilyHandler):
    """Unconditional GAN with a fully-connected (MLP) generator.

    Constructor: ``Generator(latent_dim, design_shape)`` -- no
    ``n_conds`` (the model is unconditional).
    Latent ``z`` is flat: ``(B, L)`` (engiopt's adapters use
    ``th.randn((B, latent_dim))``, e.g. ``GAN2D._sample`` in
    ``engiopt/generators/gan_2d/adapter.py``).
    Forward call: ``model(z)`` -- one tensor, no conditioning.
    Family invariant: at least one ``nn.Linear`` layer (a pure-Conv
    generator would expect a spatial ``z`` and crash on ``(B, L)``
    input -- the wrong family for this handler).
    """

    def construct(
        self,
        model_cls: type,
        *,
        latent_dim: int,
        problem: ProblemContract,
    ) -> nn.Module:
        return construct_model(
            model_cls, latent_dim=latent_dim, problem=problem, family="gan"
        )

    def forward(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        latent_dim: int,
        problem: ProblemContract,  # noqa: ARG002  # consumed by other handlers
    ) -> th.Tensor:
        z = th.randn((batch_size, latent_dim))
        with th.no_grad():
            return model(z)

    def family_check(self, model: nn.Module) -> tuple[bool, str, dict[str, Any]]:
        linear_layers = [
            type(m).__name__ for m in model.modules() if isinstance(m, nn.Linear)
        ]
        if linear_layers:
            return (
                True,
                f"MLP generator ({len(linear_layers)} Linear layer(s))",
                {"linear_layers": linear_layers},
            )
        return (
            False,
            "generator has no nn.Linear layers -- looks like a pure-Conv "
            "network, not the MLP GAN family. A spatial-z generator would "
            "fail forward on the flat (B, L) probe this handler runs.",
            {"linear_layers": []},
        )


# ---------------------------------------------------------------------------
# Diffusion (diffusion_2d_cond, diffusion_1d) -- UNet from ``diffusers``
# ---------------------------------------------------------------------------


class DiffusionHandler(FamilyHandler):
    """Conditional diffusion model with a UNet denoiser from ``diffusers``.

    Constructor: ``UNet2DConditionModel(sample_size, in_channels=1,
    out_channels=1, cross_attention_dim=64, block_out_channels=...,
    down_block_types=..., up_block_types=..., layers_per_block=2,
    transformer_layers_per_block=1, encoder_hid_dim=problem.n_conds,
    only_cross_attention=True)``. Delegates to
    :func:`construct_model` so the exact kwargs live in one place.

    Forward call: ``model(sample, timestep, encoder_hidden_states).sample``
    -- one denoising step. The diffusers UNet returns a dataclass
    whose ``.sample`` attribute is the noise prediction (same shape
    as the input ``sample``).

      * ``sample``: ``(B, 1, H, W)`` noisy image at timestep ``t``.
      * ``timestep``: a single int tensor (``th.zeros(B, dtype=long)``
        is enough -- we just need a step from the schedule, not the
        full reverse process).
      * ``encoder_hidden_states``: ``(B, 1, n_conds)`` conditioning
        embedding -- matches engiopt's training file at
        ``diffusion_2d_cond.py`` line ~330
        (``encoder_hid_dim = len(cond_keys)``, the scalar dataset
        conditions from ``engiopt.transforms.condition_keys``).

    Family invariant: at least one attention / transformer module
    (diffusers UNet has cross-attention blocks; a pure-Conv generator
    would not be the diffusion family). A few module-class-name
    substrings are sufficient -- we don't want to import every
    diffusers internal just for type-isinstance checks.
    """

    # diffusion encoder_hidden_states expects a (B, seq_len, encoder_hid_dim)
    # tensor. The engiopt training file uses seq_len=1 (one "token" per
    # condition vector).
    _ENCODER_SEQ_LEN = 1

    # Names that mark a diffusers-UNet-specific submodule. Tightened
    # from bare ``"Attention"`` (which would match any
    # ``MultiheadAttention`` / ``SelfAttentionLayer`` -- false-positive
    # for a hypothetical future ViT-based GAN) to two diffusers-UNet
    # signatures: ``CrossAttnDownBlock2D`` / ``CrossAttnUpBlock2D`` /
    # ``UNetMidBlock2DCrossAttn`` (the cross-attention blocks the
    # canonical engiopt source instantiates) and the wrapped
    # ``Transformer2DModel`` instances inside them. 23 matches on the
    # real ``UNet2DConditionModel``, zero matches on a plain Conv
    # generator -- enough to distinguish without over-broad hits.
    _ATTENTION_NAME_HINTS: tuple[str, ...] = (
        "CrossAttn",
        "Transformer2DModel",
    )

    def construct(
        self,
        model_cls: type,
        *,
        latent_dim: int,
        problem: ProblemContract,
    ) -> nn.Module:
        return construct_model(
            model_cls, latent_dim=latent_dim, problem=problem, family="diffusion"
        )

    def forward(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        latent_dim: int,  # noqa: ARG002 -- diffusion has no latent input
        problem: ProblemContract,
    ) -> th.Tensor:
        sample_shape = (batch_size, 1, *problem.design_shape)
        sample = th.randn(sample_shape)
        timestep = th.zeros((batch_size,), dtype=th.long)
        encoder_hidden_states = th.randn(
            (batch_size, self._ENCODER_SEQ_LEN, problem.n_conds)
        )
        with th.no_grad():
            out = model(sample, timestep, encoder_hidden_states=encoder_hidden_states)
        # diffusers UNet always returns a ``UNet2DConditionOutput``
        # dataclass with ``.sample``; we unwrap it so the downstream
        # output-shape assertion works on a plain Tensor like the
        # other handlers. No defensive fallback -- if diffusers ever
        # changes the return type, the AttributeError here is louder
        # (and points at the right line) than a cryptic ``.shape``
        # failure two checks downstream.
        return out.sample

    def family_check(self, model: nn.Module) -> tuple[bool, str, dict[str, Any]]:
        attention_modules = [
            type(m).__name__
            for m in model.modules()
            if any(hint in type(m).__name__ for hint in self._ATTENTION_NAME_HINTS)
        ]
        if attention_modules:
            return (
                True,
                f"diffusion UNet with attention ({len(attention_modules)} "
                f"attention/transformer module(s))",
                {"attention_modules": attention_modules},
            )
        return (
            False,
            "model has no attention/transformer modules -- looks like a "
            "pure-Conv generator, not the diffusion family. The eval "
            "companion's denoising loop expects cross-attention on "
            "the conditioning embeddings.",
            {"attention_modules": []},
        )


# ---------------------------------------------------------------------------
# VQGAN (vqgan) -- VQ-VAE-style codebook + encoder/decoder + transformer
# ---------------------------------------------------------------------------


class VqganHandler(FamilyHandler):
    """VQGAN model (engiopt's own ``VQGAN`` class, NOT diffusers').

    Constructor: 13 canonical engiopt kwargs (see :func:`construct_model`
    for the full list). ``is_c=False`` selects the unconditional
    Stage-1 VQGAN (the primary model_type); ``image_size=128`` is
    engiopt's canonical upsampled input size.

    Forward call: ``model(designs)`` where ``designs`` is
    ``(B, 1, image_size, image_size)``. Returns a 3-tuple
    ``(decoded, indices, q_loss)``; we unwrap ``decoded`` so the
    downstream validator check sees a plain Tensor. The decoded
    image is then bilinear-resized to ``problem.design_shape`` --
    mirrors the resize engiopt's evaluator does (``VQGANGenerator._sample``
    via ``engiopt.transforms.resize_to``) -- so the
    validator's ``out.numel() == B * prod(design_shape)`` assertion
    passes for any problem the VQGAN is paired with.

    Family invariant: the model has a ``Codebook`` submodule (VQ-VAE's
    discrete-latent quantizer). A pure-AE without a codebook would be
    the wrong family for vqgan.
    """

    def construct(
        self,
        model_cls: type,
        *,
        latent_dim: int,
        problem: ProblemContract,
    ) -> nn.Module:
        return construct_model(
            model_cls, latent_dim=latent_dim, problem=problem, family="vqgan"
        )

    def forward(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        latent_dim: int,  # noqa: ARG002 -- VQGAN's input shape is fixed
        problem: ProblemContract,
    ) -> th.Tensor:
        # VQGAN is a 2D algorithm: encoder/decoder are Conv2d /
        # ConvTranspose2d. The bilinear resize below also requires
        # exactly 2 spatial dims. Pairing vqgan with a 1D or 3D
        # problem is not a supported (problem, algorithm) combo;
        # fail fast with a clear message instead of letting
        # ``F.interpolate`` raise a cryptic shape error two lines
        # later. (CGanCnnHandler / DiffusionHandler handle arbitrary
        # spatial ranks via the trailing-ones pattern; VqganHandler
        # doesn't, because engiopt's VQGAN architecture itself is
        # 2D-only.)
        if len(problem.design_shape) != 2:  # noqa: PLR2004 -- "2D" is literal
            msg = (
                f"VqganHandler.forward only supports 2D problems "
                f"(design_shape with 2 dimensions); got "
                f"{len(problem.design_shape)}D shape "
                f"{problem.design_shape!r} for problem "
                f"{problem.problem_id!r}. VQGAN is a 2D algorithm; "
                "pairing it with a 1D or 3D problem is not a "
                "supported (problem, algorithm) combo."
            )
            raise ValueError(msg)
        designs = th.randn(batch_size, 1, _VQGAN_IMAGE_SIZE, _VQGAN_IMAGE_SIZE)
        with th.no_grad():
            decoded, _indices, _q_loss = model(designs)
        # Resize back to the problem's native shape so the validator's
        # numel-based output-shape check matches. Mirrors what engiopt's
        # evaluator does (``VQGANGenerator._sample`` in
        # ``engiopt/generators/vqgan/adapter.py``). Bilinear is
        # safe enough for a forward-pass smoke test (the actual
        # ``resize_to`` engiopt uses is a thin wrapper around it,
        # bicubic by default).
        return th.nn.functional.interpolate(
            decoded,
            size=problem.design_shape,
            mode="bilinear",
            align_corners=False,
        )

    def family_check(self, model: nn.Module) -> tuple[bool, str, dict[str, Any]]:
        # Substring match on ``"Codebook"`` -- same convention
        # :class:`DiffusionHandler` uses for its
        # ``_ATTENTION_NAME_HINTS``. Name-couples to engiopt's internal
        # class (``engiopt.generators.vqgan.utils.Codebook``). An import-guarded
        # ``isinstance`` check would be stronger against an
        # upstream rename, but the live integration test
        # ``test_engiopt_vqgan_passes_all_four`` instantiates the real
        # engiopt VQGAN -- a rename surfaces there immediately
        # (family_check returns False -> contract fails -> test fails)
        # before any silent regression ships.
        codebook_modules = [
            type(m).__name__ for m in model.modules() if "Codebook" in type(m).__name__
        ]
        if codebook_modules:
            return (
                True,
                f"VQGAN with VQ-VAE codebook ({len(codebook_modules)} "
                f"Codebook module(s))",
                {"codebook_modules": codebook_modules},
            )
        return (
            False,
            "model has no Codebook submodule -- looks like a plain "
            "autoencoder, not the VQGAN family. The discrete latent "
            "codebook is the distinctive VQ-VAE structure.",
            {"codebook_modules": []},
        )


# ---------------------------------------------------------------------------
# VAE (cgan_vae) -- 3-network bundle (Encoder + Generator3D + Discriminator3D)
# ---------------------------------------------------------------------------


class VaeHandler(FamilyHandler):
    """cgan_vae's Generator3D -- the primary model in the 3-net VAE bundle.

    Constructor: ``(latent_dim, n_conds, design_shape)``. Same shape as
    the cgan family, so this handler delegates to
    ``construct_model(..., family="vae")`` and the cgan branch handles
    it (``"vae"`` is a member of :data:`CONDITIONAL_FAMILIES`).

    Forward call: ``model(z, c)`` with flat ``z = (B, latent_dim)`` and
    flat ``c = (B, n_conds)``. Generator3D reshapes both to
    ``(B, *, 1, 1, 1)`` internally before the upsampling stack, so the
    handler does NOT pre-shape with trailing-ones (unlike
    :class:`CGanCnnHandler`, which feeds spatial latents directly).

    Output is always ``(B, 1, 64, 64, 64)`` regardless of
    ``problem.design_shape`` -- engiopt's Generator3D hardcodes the
    five upsampling stages reaching 64^3. We center-crop to
    ``design_shape`` so problems with smaller native shapes
    (e.g. heatconduction3d's (51, 51, 51)) still satisfy the
    validator's ``out.numel() == B * prod(design_shape)`` check.
    Same trick :class:`CGanCnnHandler` uses for cgan_cnn_3d's
    Generator3D -- the two classes have identical output-shape
    behaviour by coincidence of the engiopt design (both bake in a
    64^3 stack).

    Family invariant: the model contains at least one Conv3d /
    ConvTranspose3d layer (the volumetric upsampling spine). A
    pure-2D generator would be the wrong family for cgan_vae.

    Bundle note: cgan_vae's wandb artifact is a single ``_models``
    artifact carrying Encoder + Generator3D + Discriminator3D
    state_dicts. The contract's ``primary_model_type="models"``
    drives the artifact-name check; ``primary_checkpoint_key="generator"``
    drives the checkpoint-key check (same divergence pattern as
    cgan_cnn_3d, but for a different reason -- here the bundle holds
    three nets, and Generator3D's slot is the dict key ``"generator"``).
    """

    def construct(
        self,
        model_cls: type,
        *,
        latent_dim: int,
        problem: ProblemContract,
    ) -> nn.Module:
        return construct_model(
            model_cls, latent_dim=latent_dim, problem=problem, family="vae"
        )

    def forward(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        latent_dim: int,
        problem: ProblemContract,
    ) -> th.Tensor:
        # Flat z and c -- Generator3D reshapes internally. (CGanCnnHandler
        # feeds spatial trailing-ones because its target classes do NOT
        # reshape; the convention differs between the two CNN-3D
        # architectures.)
        z = th.randn((batch_size, latent_dim))
        c = th.randn((batch_size, problem.n_conds))
        with th.no_grad():
            out = model(z, c)
        # Generator3D always emits (B, 1, 64, 64, 64) regardless of
        # design_shape. Crop down when (and only when) it's safe to:
        # output must be a Tensor AND every spatial dim must already
        # be >= the target. Mirrors the gate in CGanCnnHandler.forward
        # so the validator's "returned <type>" / "not reshapeable"
        # diagnostic paths still flow through downstream.
        if isinstance(out, th.Tensor):
            spatial = tuple(out.shape[-len(problem.design_shape) :])
            if all(s >= d for s, d in zip(spatial, problem.design_shape, strict=True)):
                out = _center_crop_to_design_shape(out, problem.design_shape)
        return out

    def family_check(self, model: nn.Module) -> tuple[bool, str, dict[str, Any]]:
        # cgan_vae's Generator3D is a Conv3d / ConvTranspose3d stack.
        # Reusing _CONV_TYPES catches all 6 conv variants; a future
        # cgan_vae_2d (if engiopt ever ships one) would still match.
        conv_layers = [
            type(m).__name__ for m in model.modules() if isinstance(m, _CONV_TYPES)
        ]
        if conv_layers:
            return (
                True,
                f"VAE volumetric generator ({len(conv_layers)} conv layer(s))",
                {"conv_layers": conv_layers},
            )
        return (
            False,
            "generator has no Conv* layers -- looks like a pure-MLP "
            "model, not the VAE family. cgan_vae's Generator3D builds "
            "a volumetric design via Conv3d / ConvTranspose3d upsampling.",
            {"conv_layers": []},
        )


# ---------------------------------------------------------------------------
# Bezier (gan_bezier) -- parametric Bezier curve Generator with 6-tuple forward
# ---------------------------------------------------------------------------


class GanBezierHandler(FamilyHandler):
    """gan_bezier's Generator -- a Bezier-parametric design generator.

    Constructor: ``(latent_dim, noise_dim, n_control_points,
    n_data_points, design_scalars_normalizer, ...)`` -- 5 required
    kwargs, no ``design_shape`` (only the Discriminator takes
    design_shape, and we never instantiate it here). Detected via
    :func:`_signature_takes` on ``n_control_points`` and built via
    :func:`construct_model`'s bezier detour in the gan branch.

    Forward call: ``model(c, z)`` where ``c`` is the latent code
    ``(B, latent_dim)`` and ``z`` is the noise ``(B, _BEZIER_NOISE_DIM)``.
    Returns a 6-tuple ``(dp, cp, w, ub, db, sf)``; we unwrap ``dp``
    (the data points) as the primary output so the downstream
    validator sees a plain Tensor with shape ``(B, 2, n_data_points)``
    -- ``2`` is the (x, y) coordinate channels of a 2D Bezier curve.

    Family invariant: the model has a :class:`BezierLayer`-named
    submodule (engiopt's curve-evaluation block) -- the distinctive
    structural fingerprint of the bezier family. A pure-MLP /
    pure-Conv generator without it would be the wrong family for
    gan_bezier. Same substring-match convention :class:`DiffusionHandler`
    and :class:`VqganHandler` use.
    """

    def construct(
        self,
        model_cls: type,
        *,
        latent_dim: int,
        problem: ProblemContract,
    ) -> nn.Module:
        return construct_model(
            model_cls, latent_dim=latent_dim, problem=problem, family="gan"
        )

    def forward(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        latent_dim: int,
        problem: ProblemContract,  # noqa: ARG002 -- bezier shape is intrinsic
    ) -> th.Tensor:
        # gan_bezier's forward takes the latent code ``c`` and the
        # Bezier-specific noise ``z`` as TWO positional args (most
        # other gan generators take only ``z``). ``c`` and ``z`` are
        # both flat (B, *) tensors; engiopt samples ``c`` from a
        # uniform and ``z`` from a normal but here a standard normal
        # for both is fine -- the validator only cares about the
        # output shape.
        c = th.randn((batch_size, latent_dim))
        z = th.randn((batch_size, _BEZIER_NOISE_DIM))
        with th.no_grad():
            out = model(c, z)
        # Generator.forward returns a 6-tuple -- ``dp`` (data points,
        # the actual design output) is the first element. Unwrap so
        # the validator's downstream output-shape check sees a Tensor,
        # not a tuple. Mirrors what :class:`VqganHandler.forward` does
        # for VQGAN's 3-tuple return.
        return out[0]

    def family_check(self, model: nn.Module) -> tuple[bool, str, dict[str, Any]]:
        # Substring match on ``"Bezier"`` (catches ``BezierLayer`` --
        # the curve-evaluation block engiopt defines locally in
        # ``gan_bezier.py``). Same name-coupling convention used by
        # :class:`DiffusionHandler` and :class:`VqganHandler`; the
        # live integration test against the real engiopt source
        # surfaces an upstream rename immediately.
        bezier_modules = [
            type(m).__name__ for m in model.modules() if "Bezier" in type(m).__name__
        ]
        if bezier_modules:
            return (
                True,
                f"bezier-parametric generator ({len(bezier_modules)} "
                f"BezierLayer module(s))",
                {"bezier_modules": bezier_modules},
            )
        return (
            False,
            "generator has no BezierLayer submodule -- looks like a "
            "plain MLP / Conv generator, not the bezier family. The "
            "curve-evaluation block is the distinctive structure that "
            "separates gan_bezier from gan_1d / gan_2d.",
            {"bezier_modules": []},
        )


# ---------------------------------------------------------------------------
# PixelCNN (pixel_cnn_pp_2d) -- autoregressive masked-conv image model
# ---------------------------------------------------------------------------


class PixelCnnHandler(FamilyHandler):
    """PixelCNN++ -- engiopt's own ``PixelCNNpp`` autoregressive model.

    Constructor: 7 canonical engiopt kwargs (see
    :func:`construct_model` for the full list). ``input_channels``
    is hardcoded to 1 (engiopt's instantiation); ``nr_conditions``
    is the only kwarg threading through ``problem.n_conds``.

    Forward call: ``model(x, c)`` where ``x`` is
    ``(B, 1, H, W)`` design-shaped noise and ``c`` is
    ``(B, n_conds)``. Returns a single Tensor of shape
    ``(B, 3*nr_logistic_mix, H, W)`` -- the parameters of a
    discretized mixture-of-logistics distribution over pixel values,
    NOT a sampled image. (Sampling is autoregressive and requires
    the engiopt sampling loop at ``pixel_cnn_pp_2d.py``; the
    contract validator only needs to confirm the model produces a
    Tensor with the right shape.)

    Family invariant: at least one ``DownShifted``-prefixed Conv
    submodule (engiopt's masked-convolution blocks at
    ``pixel_cnn_pp_2d.py``). A plain Conv generator without
    masked convs would be the wrong family for pixel_cnn_pp_2d --
    the autoregressive structure is the distinctive marker.
    """

    def construct(
        self,
        model_cls: type,
        *,
        latent_dim: int,
        problem: ProblemContract,
    ) -> nn.Module:
        # PixelCNN has no latent input, but we thread ``latent_dim``
        # through to ``construct_model`` for signature uniformity --
        # the pixelcnn branch ignores it.
        return construct_model(
            model_cls, latent_dim=latent_dim, problem=problem, family="pixelcnn"
        )

    def forward(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        latent_dim: int,  # noqa: ARG002 -- PixelCNN has no latent input
        problem: ProblemContract,
    ) -> th.Tensor:
        # PixelCNN is 2D-only -- engiopt's
        # ``DownShiftedConv2d`` / ``DownRightShiftedConv2d`` blocks
        # are Conv2d under the hood. Pairing with a 1D or 3D
        # problem is unsupported; fail fast with a clear
        # ``ValueError`` instead of letting the underlying Conv2d
        # raise a cryptic shape error. Mirrors
        # :class:`VqganHandler.forward`'s guard.
        if len(problem.design_shape) != 2:  # noqa: PLR2004 -- "2D" is literal
            msg = (
                f"PixelCnnHandler.forward only supports 2D problems "
                f"(design_shape with 2 dimensions); got "
                f"{len(problem.design_shape)}D shape "
                f"{problem.design_shape!r} for problem "
                f"{problem.problem_id!r}. PixelCNN++ is a 2D model; "
                "pairing it with a 1D or 3D problem is not a "
                "supported (problem, algorithm) combo."
            )
            raise ValueError(msg)
        x = th.randn((batch_size, 1, *problem.design_shape))
        c = th.randn((batch_size, problem.n_conds))
        with th.no_grad():
            return model(x, c)

    def family_check(self, model: nn.Module) -> tuple[bool, str, dict[str, Any]]:
        # Substring match on ``"DownShifted"`` -- catches both
        # ``DownShiftedConv2d`` (masks future rows) and
        # ``DownRightShiftedConv2d`` (masks future rows + columns),
        # the two masked-conv variants engiopt defines locally at
        # ``pixel_cnn_pp_2d.py``. Same name-coupling
        # convention :class:`DiffusionHandler` / :class:`VqganHandler`
        # / :class:`GanBezierHandler` use.
        masked_conv_modules = [
            type(m).__name__
            for m in model.modules()
            if "DownShifted" in type(m).__name__
        ]
        if masked_conv_modules:
            return (
                True,
                f"autoregressive masked-conv model ({len(masked_conv_modules)} "
                f"masked-conv module(s))",
                {"masked_conv_modules": masked_conv_modules},
            )
        return (
            False,
            "model has no DownShifted* submodules -- looks like a "
            "plain Conv model, not the PixelCNN family. The "
            "autoregressive masked convolutions are the distinctive "
            "structure separating PixelCNN from VAE / diffusion.",
            {"masked_conv_modules": []},
        )


# ---------------------------------------------------------------------------
# Diffusion 1D (diffusion_1d) -- denoising_diffusion_pytorch Unet1D variant
# ---------------------------------------------------------------------------


class Diffusion1dHandler(FamilyHandler):
    """``Unet1D`` from ``denoising_diffusion_pytorch`` -- the 1D denoiser.

    Distinct from :class:`DiffusionHandler` (which wraps the
    ``diffusers`` library's ``UNet2DConditionModel``):

      * **Constructor**: 2 kwargs (``dim``, ``channels``) vs the
        diffusers UNet's 10.
      * **Forward signature**: ``model(x, time)`` with x shaped
        ``(B, channels, seq_length)`` vs diffusers' ``model(sample,
        timestep, encoder_hidden_states).sample``.
      * **Library lineage**: ``denoising_diffusion_pytorch`` defines
        its own building blocks (``ResnetBlock``, ``SinusoidalPosEmb``)
        that don't share names with diffusers'.

    Forward call: ``model(x, time)`` where ``x`` is
    ``(B, 1, prod(design_shape))`` random noise and ``time`` is
    ``(B,)`` random timestep indices. Returns a single Tensor
    matching ``x``'s shape -- the predicted noise per the standard
    denoising objective. Single tensor return; no ``.sample``
    attribute unwrap (that's a diffusers-ism).

    Family invariant: at least one ``SinusoidalPosEmb`` submodule
    (denoising_diffusion_pytorch's time embedding). The diffusers
    UNet uses its own ``Timesteps``/``TimestepEmbedding`` blocks
    instead; checking for ``SinusoidalPosEmb`` distinguishes the
    two diffusion variants cleanly.
    """

    def construct(
        self,
        model_cls: type,
        *,
        latent_dim: int,
        problem: ProblemContract,
    ) -> nn.Module:
        return construct_model(
            model_cls, latent_dim=latent_dim, problem=problem, family="diffusion"
        )

    def forward(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        latent_dim: int,  # noqa: ARG002 -- diffusion has no latent input
        problem: ProblemContract,
    ) -> th.Tensor:
        # Unet1D expects (B, channels, seq_length). engiopt's
        # ``diffusion_1d.py`` flattens problem.design_shape into
        # ``seq_length = prod(design_shape)`` regardless of original
        # rank, then wraps Unet1D in GaussianDiffusion1D. We mirror
        # that here -- the forward smoke check works for any rank
        # problem diffusion_1d is paired with.
        import math  # noqa: PLC0415 -- only needed when forward is called

        seq_length = math.prod(problem.design_shape)
        x = th.randn((batch_size, _UNET1D_CHANNELS, seq_length))
        # Random timestep indices for the denoising step. The exact
        # range doesn't matter for shape -- denoising_diffusion_pytorch
        # samples uniformly over [0, num_timesteps); 1000 is the
        # library default.
        time = th.randint(0, 1000, (batch_size,)).long()
        with th.no_grad():
            return model(x, time)

    def family_check(self, model: nn.Module) -> tuple[bool, str, dict[str, Any]]:
        # Substring match on ``"SinusoidalPosEmb"`` (catches the
        # canonical class name + ``LearnedSinusoidalPosEmb`` /
        # ``RandomOrLearnedSinusoidalPosEmb`` siblings). Same
        # name-coupling convention :class:`DiffusionHandler` uses
        # (``Attention`` substring match for the cross-attention
        # blocks). The diffusers UNet2DConditionModel doesn't expose
        # any ``SinusoidalPosEmb``-named module, so the test
        # cleanly separates the two diffusion variants.
        sinusoidal_modules = [
            type(m).__name__
            for m in model.modules()
            if "SinusoidalPosEmb" in type(m).__name__
        ]
        if sinusoidal_modules:
            return (
                True,
                f"denoising diffusion model ({len(sinusoidal_modules)} "
                f"sinusoidal time-embedding module(s))",
                {"sinusoidal_modules": sinusoidal_modules},
            )
        return (
            False,
            "model has no SinusoidalPosEmb submodule -- looks like a "
            "non-denoising_diffusion_pytorch model. The sinusoidal "
            "time-embedding is the distinctive structure for the "
            "Unet1D variant (the diffusers UNet uses a different "
            "embedding block name).",
            {"sinusoidal_modules": []},
        )


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def _is_cnn_algorithm(algo: str) -> bool:
    """True if the algorithm name marks a CNN architecture.

    Engiopt uses the ``_cnn_`` / ``_cnn`` substring as a convention --
    ``cgan_cnn_2d`` / ``cgan_cnn_3d`` / ``gan_cnn_2d`` are CNN-based;
    bare ``gan_2d`` / ``cgan_2d`` / ``gan_1d`` / ``cgan_bezier`` are
    MLPs. We could instead introspect Conv vs Linear on the candidate
    class itself, but at *contract* time we don't have the class yet --
    we're deciding which family handler to dispatch to. The name
    convention is uniform across every algorithm currently shipping.
    """
    return "_cnn_" in algo or algo.endswith("_cnn")


def get_handler(contract: AlgorithmContract) -> FamilyHandler:  # noqa: PLR0911 -- one return per family by design
    """Pick the :class:`FamilyHandler` that matches ``contract``.

    Dispatch axes:

      * ``contract.family`` -- ``"cgan"`` is conditional (model takes
        a ``c`` arg); ``"gan"`` is not.
      * Algorithm name -- ``_cnn_`` substring marks a spatial-latent
        CNN architecture; everything else is treated as flat-latent
        MLP.

    Raises ``NotImplementedError`` for any (family, architecture) combo
    without a handler -- today only cgan_bezier (see the module
    docstring). The error names what's missing so a new engiopt family
    has a clear pointer to what to add.
    """
    is_cnn = _is_cnn_algorithm(contract.algo)
    is_conditional = contract.family == "cgan"

    if is_conditional and is_cnn:
        return CGanCnnHandler()
    if is_conditional and not is_cnn:
        return CGanMlpHandler()
    # The cgan branches above don't need a redundant ``family == "cgan"``
    # guard because ``is_conditional`` *is* that check. The gan branches
    # below DO need the explicit ``family == "gan"`` because
    # ``not is_conditional`` matches everything that isn't cgan -- a
    # future unconditional non-CNN family (e.g. ``vae``) would otherwise
    # get silently routed to GanMlpHandler instead of falling through to
    # the NotImplementedError that names the missing handler.
    if (not is_conditional) and is_cnn and contract.family == "gan":
        return GanCnnHandler()
    # Bezier is gan-family but its Generator has a fundamentally
    # different shape (no design_shape, 6-tuple forward, takes
    # ``(c, z)`` not just ``z``). Narrow by algorithm name BEFORE the
    # GanMlpHandler fallback -- same pattern diffusion_2d_cond uses
    # to claim its slot before the diffusion fall-through. The
    # ``family == "gan"`` guard matches the GanCnn / GanMlp branches
    # above: a hypothetical algorithm named "gan_bezier" under a
    # different family should fall through to NotImplementedError,
    # not silently land here.
    if contract.algo == "gan_bezier" and contract.family == "gan":
        return GanBezierHandler()
    if (not is_conditional) and (not is_cnn) and contract.family == "gan":
        return GanMlpHandler()
    # Diffusion has two architectures behind the same family label
    # with incompatible constructors + forward paths -- narrow by
    # algorithm name. ``diffusion_2d_cond`` uses UNet from
    # ``diffusers``; ``diffusion_1d`` uses Unet1D from
    # ``denoising_diffusion_pytorch``. Same algo-name narrowing
    # pattern :func:`construct_model` uses internally.
    if contract.algo == "diffusion_2d_cond" and contract.family == "diffusion":
        return DiffusionHandler()
    if contract.algo == "diffusion_1d" and contract.family == "diffusion":
        return Diffusion1dHandler()
    # VQGAN family has one algorithm today (``vqgan``); the handler
    # constructs engiopt's own VQGAN class with the canonical Stage-1
    # (unconditional) kwargs and resizes the upsampled output back to
    # the problem's design_shape.
    if contract.family == "vqgan":
        return VqganHandler()
    # VAE family has one algorithm today (cgan_vae); the handler builds
    # Generator3D (the primary class -- Encoder and Discriminator3D are
    # also persisted in the same wandb bundle but not validated here)
    # with the cgan-shaped signature and center-crops the hardcoded
    # 64^3 output to design_shape.
    if contract.family == "vae":
        return VaeHandler()
    # PixelCNN family has one algorithm today (pixel_cnn_pp_2d). The
    # handler constructs engiopt's PixelCNNpp with the 7 canonical
    # kwargs and feeds ``(B, 1, H, W)`` x + ``(B, n_conds)`` c through
    # the autoregressive masked-conv stack.
    if contract.family == "pixelcnn":
        return PixelCnnHandler()

    msg = (
        f"No FamilyHandler for algorithm {contract.algo!r} "
        f"(family={contract.family!r}, is_cnn={is_cnn}). "
        "All engiopt algorithms in the manifest today have a handler; "
        "if you're seeing this, the contract.family or contract.algo "
        "value is unexpected -- check the OVERRIDES table in "
        "``algorithm_contracts.py`` or add a new handler branch above."
    )
    raise NotImplementedError(msg)


__all__ = [
    "CONDITIONAL_FAMILIES",
    "CGanCnnHandler",
    "CGanMlpHandler",
    "Diffusion1dHandler",
    "DiffusionHandler",
    "FamilyHandler",
    "GanBezierHandler",
    "GanCnnHandler",
    "GanMlpHandler",
    "PixelCnnHandler",
    "VaeHandler",
    "VqganHandler",
    "construct_model",
    "family_uses_n_conds",
    "get_handler",
]
