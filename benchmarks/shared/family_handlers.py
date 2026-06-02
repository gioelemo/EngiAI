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

PR 4 ships two handlers (``CGanCnnHandler`` for cgan_cnn_2d /
cgan_cnn_3d, ``GanMlpHandler`` for gan_2d / gan_1d / gan_bezier).
Subsequent PRs add ``CGanMlpHandler``, ``GanCnnHandler``,
``DiffusionHandler``, ``VqganHandler``, ``PixelCnnHandler``, and
``VaeHandler`` one at a time as new (problem, algorithm) pairs join
the grid.
"""

from __future__ import annotations

import abc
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
# success-message conditional. Subsequent PRs that add a new
# conditional family (e.g. ``diffusion_cond``, ``cgan_vae``) update
# only this set; the dispatch + reporting tracks automatically.
CONDITIONAL_FAMILIES: frozenset[str] = frozenset({"cgan"})


def family_uses_n_conds(family: str) -> bool:
    """True iff the family's canonical constructor takes ``n_conds``.

    Membership test against :data:`CONDITIONAL_FAMILIES`. Exposed as a
    function so callers don't have to import the frozenset directly --
    keeps the conditional-family knowledge encapsulated.
    """
    return family in CONDITIONAL_FAMILIES


def construct_model(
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

      * ``cgan`` family (cgan_cnn_2d, cgan_cnn_3d, cgan_2d, cgan_1d,
        cgan_bezier, cgan_vae): ``(latent_dim, n_conds, design_shape)``.
      * ``gan`` family (gan_2d, gan_1d, gan_bezier, gan_cnn_2d):
        ``(latent_dim, design_shape)`` -- no ``n_conds``.

    Note: listing ``gan_cnn_2d`` here covers *constructor* dispatch
    only. End-to-end validation also needs a per-architecture
    :class:`FamilyHandler` -- for ``gan_cnn_2d`` that's
    ``GanCnnHandler``, scheduled for a later PR. Today
    ``construct_model`` would build a ``gan_cnn_2d`` candidate
    correctly, but ``get_handler`` raises ``NotImplementedError`` for
    it (no forward / family_check yet).

    Used by :func:`check_signature` / :func:`check_checkpoint` (which only
    need the constructor signature, not the full forward shape) AND by
    each :class:`FamilyHandler`'s own ``construct`` (so there's one
    source of truth -- a future tightening of the cgan-family kwargs
    updates here and the handlers track automatically).

    Other families (diffusion, VQGAN, pixelcnn, vae) need their own
    constructor shapes; subsequent PRs extend this dispatch as they
    join the grid. Today they raise ``NotImplementedError`` here
    instead of silently picking up the cgan kwargs and producing a
    misleading TypeError.
    """
    if family_uses_n_conds(family):
        return model_cls(
            latent_dim=latent_dim,
            n_conds=problem.n_conds,
            design_shape=problem.design_shape,
        )
    if family == "gan":
        return model_cls(
            latent_dim=latent_dim,
            design_shape=problem.design_shape,
        )
    msg = (
        f"construct_model: family {family!r} is not yet supported. "
        "Currently the validator routes cgan + gan families through "
        "the family-aware constructor; diffusion / vqgan / pixelcnn / "
        "vae each need their own constructor signature added here."
    )
    raise NotImplementedError(msg)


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
    not be the CNN family; this is the failure the DCGAN feasibility
    spike caught on cgan_cnn_2d).
    """

    _CONV_TYPES: tuple[type, ...] = (
        nn.Conv1d,
        nn.Conv2d,
        nn.Conv3d,
        nn.ConvTranspose1d,
        nn.ConvTranspose2d,
        nn.ConvTranspose3d,
    )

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
            return model(z, c)

    def family_check(self, model: nn.Module) -> tuple[bool, str, dict[str, Any]]:
        conv_layers = [
            type(m).__name__ for m in model.modules() if isinstance(m, self._CONV_TYPES)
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
# Unconditional GAN, MLP architecture (gan_2d, gan_1d, gan_bezier)
# ---------------------------------------------------------------------------


class GanMlpHandler(FamilyHandler):
    """Unconditional GAN with a fully-connected (MLP) generator.

    Constructor: ``Generator(latent_dim, design_shape)`` -- no
    ``n_conds`` (the model is unconditional).
    Latent ``z`` is flat: ``(B, L)`` (the eval companions use
    ``th.randn((B, latent_dim))``, e.g. gan_2d's
    ``evaluate_gan_2d.py``).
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


def get_handler(contract: AlgorithmContract) -> FamilyHandler:
    """Pick the :class:`FamilyHandler` that matches ``contract``.

    Dispatch axes:

      * ``contract.family`` -- ``"cgan"`` is conditional (model takes
        a ``c`` arg); ``"gan"`` is not.
      * Algorithm name -- ``_cnn_`` substring marks a spatial-latent
        CNN architecture; everything else is treated as flat-latent
        MLP.

    Raises ``NotImplementedError`` for families and (family,
    architecture) combos we haven't shipped a handler for yet. The
    error names what's missing so subsequent PRs know what to add.
    """
    is_cnn = _is_cnn_algorithm(contract.algo)
    is_conditional = contract.family == "cgan"

    if is_conditional and is_cnn:
        return CGanCnnHandler()
    if (not is_conditional) and (not is_cnn) and contract.family == "gan":
        return GanMlpHandler()

    msg = (
        f"No FamilyHandler for algorithm {contract.algo!r} "
        f"(family={contract.family!r}, is_cnn={is_cnn}). "
        "Subsequent PRs add handlers for the remaining "
        "(family, cnn/mlp) combos: CGanMlpHandler (cgan_2d / "
        "cgan_1d / cgan_bezier), GanCnnHandler (gan_cnn_2d), "
        "DiffusionHandler (diffusion_*), VqganHandler (vqgan), "
        "PixelCnnHandler (pixel_cnn_pp_2d), VaeHandler (cgan_vae)."
    )
    raise NotImplementedError(msg)


__all__ = [
    "CONDITIONAL_FAMILIES",
    "CGanCnnHandler",
    "FamilyHandler",
    "GanMlpHandler",
    "construct_model",
    "family_uses_n_conds",
    "get_handler",
]
