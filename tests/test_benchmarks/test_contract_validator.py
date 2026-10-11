"""Tests for benchmarks/shared/contract_validator.py.

Positive case: engiopt's real `cgan_cnn_2d.py` -- the canonical contract
honouring file. All four section-4 contracts must pass.

Negative cases: derived from the positive file with a targeted single-
contract violation. Each test confirms that exactly the expected
contract fails while the others continue to pass (or, when an upstream
check fails, are skipped). The "import-fail" case exercises the
exception-handling path where the three dynamic checks (symbol,
signature, checkpoint) fail while the static `artifact_name` check
remains independent and can still pass.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.shared.algorithm_contracts import (
    AlgorithmContract,
    resolve_algorithm_contract,
)
from benchmarks.shared.contract_validator import (
    DEFAULT_CONTRACT,
    DEFAULT_PROBLEM,
    check_artifact_name,
    check_checkpoint,
    check_sample,
    check_signature,
    validate,
    validate_with_module,
)
from benchmarks.shared.problem_contracts import ProblemContract


def _copy_with_substitution(src: Path, dst: Path, old: str, new: str) -> Path:
    """Make a derived candidate by replacing `old` with `new` in `src`."""
    text = src.read_text()
    if old not in text:
        raise AssertionError(
            f"setup error: pattern {old!r} not found in {src} -- the test's "
            "assumption about the reference file is stale."
        )
    dst.write_text(text.replace(old, new))
    return dst


def _assert_upstream_honours_its_contracts(report: object) -> None:
    """Assert the three contracts engiopt's own source still satisfies.

    ``artifact_name`` is deliberately not among them. Since EngiOpt PR #75 the
    training scripts save through ``save_checkpoint_package(checkpoint_backend=
    "hf")`` and never call ``wandb.Artifact(...)``, so asserting it against
    upstream source now tests a convention upstream has left behind.

    The CHECK itself stays, and stays load-bearing -- EngiAI's own templates log
    wandb artifacts and ``functional_eval._download_checkpoint`` resolves them by
    that exact suffix. It simply became a harness contract rather than an engiopt
    one, and is covered against our templates and agent candidates instead. See
    ``test_engiai_template_still_honours_artifact_name``.
    """
    assert report.symbol.ok, report.symbol.detail  # type: ignore[attr-defined]
    assert report.signature.ok, report.signature.detail  # type: ignore[attr-defined]
    assert report.checkpoint.ok, report.checkpoint.detail  # type: ignore[attr-defined]


@pytest.mark.unit
def test_engiopt_cgan_cnn_2d_passes_all_four(cgan_cnn_2d_path: Path) -> None:
    """Positive: the canonical engiopt file honours all four contracts."""
    report = validate(cgan_cnn_2d_path)
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail
    assert report.checkpoint.ok, report.checkpoint.detail
    _assert_upstream_honours_its_contracts(report)


@pytest.mark.unit
def test_engiopt_cgan_cnn_3d_passes_all_four(
    cgan_cnn_3d_path: Path,
) -> None:
    """cgan_cnn_3d honours all four contracts on heatconduction3d.

    Two PRs are load-bearing here:

    * PR 7a's center-crop in ``CGanCnnHandler.forward`` bridges
      Generator3D's hardcoded ``(B, 1, 64, 64, 64)`` output to
      heatconduction3d's ``(51, 51, 51)`` -- mirroring the eval
      companion's hand-coded crop at
      ``evaluate_cgan_cnn_3d.py:104-109`` so contract 4 (forward)
      and the validator's numel check pass.
    * PR 7b's ``primary_checkpoint_key="generator"`` override
      (paired with the new field on AlgorithmContract +
      :attr:`effective_primary_checkpoint_key`) accommodates the
      engiopt-side inconsistency where ``cgan_cnn_3d.py`` saves
      under ``ckpt_gen["generator"]`` (line 660) but logs the
      wandb artifact as ``..._generator_3d``. The contract-3 AST
      walk now looks for the right dict key.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST
    from benchmarks.shared.problem_contracts import PROBLEM_MANIFEST

    report = validate(
        cgan_cnn_3d_path,
        contract=ALGORITHM_MANIFEST["cgan_cnn_3d"],
        problem=PROBLEM_MANIFEST["heatconduction3d"],
    )
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail
    assert report.checkpoint.ok, report.checkpoint.detail
    _assert_upstream_honours_its_contracts(report)


@pytest.mark.unit
def test_engiopt_cgan_2d_passes_all_four(cgan_2d_path: Path) -> None:
    """Positive: cgan_2d honours all four contracts via PR 7b's
    :class:`CGanMlpHandler`. The Generator is a conditional MLP with
    a flat ``(B, latent_dim)+(B, n_conds)`` input shape -- same
    construct signature as the cgan_cnn variants (via
    ``construct_model("cgan")``) but a different forward shape than
    :class:`CGanCnnHandler`.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST

    report = validate(cgan_2d_path, contract=ALGORITHM_MANIFEST["cgan_2d"])
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail
    assert report.checkpoint.ok, report.checkpoint.detail
    _assert_upstream_honours_its_contracts(report)


@pytest.mark.unit
def test_engiopt_gan_cnn_2d_passes_all_four(gan_cnn_2d_path: Path) -> None:
    """Positive: gan_cnn_2d honours all four contracts via PR 7b's
    :class:`GanCnnHandler`. The Generator is an unconditional CNN
    with a spatial ``(B, latent_dim, 1, 1)`` input -- same construct
    signature as the gan MLP variants (via ``construct_model("gan")``)
    but a different forward shape than :class:`GanMlpHandler`.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST

    report = validate(gan_cnn_2d_path, contract=ALGORITHM_MANIFEST["gan_cnn_2d"])
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail
    assert report.checkpoint.ok, report.checkpoint.detail
    _assert_upstream_honours_its_contracts(report)


@pytest.mark.unit
def test_engiopt_gan_1d_passes_all_four(gan_1d_path: Path) -> None:
    """Positive: gan_1d honours all four contracts via PR 7d's
    auto-detected ``design_normalizer`` injection. The 1D Generator's
    constructor adds a ``design_normalizer: Normalizer`` kwarg on top
    of the canonical ``(latent_dim, design_shape)`` gan signature;
    :func:`construct_model` detects the extra kwarg via
    :func:`_signature_takes` and injects a
    :class:`_DummyNormalizer`. Zero handler-side changes -- the
    existing :class:`GanMlpHandler` validates gan_1d unchanged.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST

    report = validate(gan_1d_path, contract=ALGORITHM_MANIFEST["gan_1d"])
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail
    assert report.checkpoint.ok, report.checkpoint.detail
    _assert_upstream_honours_its_contracts(report)


@pytest.mark.unit
def test_engiopt_cgan_1d_passes_all_four(cgan_1d_path: Path) -> None:
    """Positive: cgan_1d honours all four contracts via PR 7d's
    auto-detected normalizer injection. cgan_1d's Generator adds
    TWO normalizer kwargs (``design_normalizer`` AND
    ``conds_normalizer``) on top of the cgan canonical signature;
    both get detected and injected as :class:`_DummyNormalizer`
    instances. Zero handler-side changes.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST

    report = validate(cgan_1d_path, contract=ALGORITHM_MANIFEST["cgan_1d"])
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail
    assert report.checkpoint.ok, report.checkpoint.detail
    _assert_upstream_honours_its_contracts(report)


@pytest.mark.unit
def test_engiopt_pixel_cnn_pp_2d_passes_all_four(
    pixel_cnn_pp_2d_path: Path,
) -> None:
    """Positive: pixel_cnn_pp_2d honours all four contracts via PR 8's
    new ``pixelcnn`` branch in :func:`construct_model`. The engiopt
    ``PixelCNNpp`` class has 7 required-ish kwargs (5 from the
    canonical Args defaults + ``input_channels=1`` + ``nr_conditions``)
    that need to be threaded explicitly -- this PR adds them.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST

    report = validate(
        pixel_cnn_pp_2d_path, contract=ALGORITHM_MANIFEST["pixel_cnn_pp_2d"]
    )
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail
    assert report.checkpoint.ok, report.checkpoint.detail
    _assert_upstream_honours_its_contracts(report)


@pytest.mark.unit
def test_engiopt_diffusion_1d_passes_all_four(diffusion_1d_path: Path) -> None:
    """Positive: diffusion_1d honours all four contracts via PR 8's
    new ``Unet1D`` arm in the ``diffusion`` branch of
    :func:`construct_model`. The arm gates on ``model_cls.__name__``:

      * ``UNet2DConditionModel`` (diffusers) -> the 10 PR 5 kwargs
      * ``Unet1D`` (denoising_diffusion_pytorch) -> 2 kwargs
        (``dim=_UNET1D_DIM``, ``channels=_UNET1D_CHANNELS``)

    Pre-PR-8, the Unet1D branch raised NotImplementedError at the
    construct step -- this PR closes that gap.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST

    report = validate(diffusion_1d_path, contract=ALGORITHM_MANIFEST["diffusion_1d"])
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail
    assert report.checkpoint.ok, report.checkpoint.detail
    _assert_upstream_honours_its_contracts(report)


@pytest.mark.unit
def test_engiopt_gan_bezier_passes_all_four(gan_bezier_path: Path) -> None:
    """Positive: gan_bezier honours all four contracts via PR 7e's
    bezier branch in :func:`construct_model`. The bezier Generator
    has a fundamentally different shape than other gans:

      * 4 bezier-specific construction kwargs (``noise_dim``,
        ``n_control_points``, ``n_data_points``, plus
        ``design_scalars_normalizer``); detected via
        ``_signature_takes(model_cls, "n_control_points")``.
      * No ``design_shape`` -- only the Discriminator declares it.
      * ``(c, z)`` forward returning a 6-tuple; unwrapped to ``dp``
        by :class:`GanBezierHandler.forward`.

    The four contracts don't exercise the forward path
    (``check_checkpoint`` only does state_dict round-trip), so the
    construct branch alone is sufficient for the contract layer.
    Handler-level forward + family_check coverage lives in
    :file:`test_family_handlers.py`.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST

    report = validate(gan_bezier_path, contract=ALGORITHM_MANIFEST["gan_bezier"])
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail
    assert report.checkpoint.ok, report.checkpoint.detail
    _assert_upstream_honours_its_contracts(report)


@pytest.mark.unit
def test_engiopt_cgan_vae_passes_all_four(cgan_vae_path: Path) -> None:
    """Positive: cgan_vae honours all four contracts via PR 7c's
    :class:`VaeHandler`. The primary class is ``Generator3D`` (the
    sole entry in ``class_names``), but the engiopt source persists
    three networks (encoder + generator + discriminator) into a single
    ``_models`` wandb artifact. That bundle drives two divergences from
    the cgan_cnn_2d baseline, both handled by PR 7b's
    ``primary_checkpoint_key``:

      * Wandb artifact suffix is ``_models`` (drives the
        artifact-name check via ``primary_model_type="models"``)
      * State_dict key for Generator3D inside the bundle is
        ``"generator"`` (drives the checkpoint check via
        ``primary_checkpoint_key="generator"``).
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST

    report = validate(cgan_vae_path, contract=ALGORITHM_MANIFEST["cgan_vae"])
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail
    assert report.checkpoint.ok, report.checkpoint.detail
    _assert_upstream_honours_its_contracts(report)


@pytest.mark.unit
def test_engiopt_vqgan_passes_all_four(vqgan_path: Path) -> None:
    """Positive: vqgan honours all four contracts via PR 6's family-aware path.

    The primary model_type for vqgan is ``"vqgan"`` (the unconditional
    Stage-1 VQGAN, ``is_c=False``). PR 6's ``construct_model``
    instantiates engiopt's ``VQGAN`` class with the canonical 13 kwargs
    from ``vqgan.py:793-806``; ``VqganHandler.forward`` runs the model
    on ``(B, 1, 128, 128)`` noise, unwraps the 3-tuple, and resizes back
    to ``problem.design_shape`` so the validator's numel-based output-
    shape check passes for any paired problem.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST

    report = validate(vqgan_path, contract=ALGORITHM_MANIFEST["vqgan"])
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail
    assert report.checkpoint.ok, report.checkpoint.detail
    _assert_upstream_honours_its_contracts(report)


@pytest.mark.unit
def test_engiopt_diffusion_2d_cond_passes_all_four(
    diffusion_2d_cond_path: Path,
) -> None:
    """Positive: diffusion_2d_cond honours all four contracts via the
    family-aware path PR 5 introduced.

    The canonical engiopt source imports ``UNet2DConditionModel`` from
    the ``diffusers`` library; PR 5 fixed PR 1's OVERRIDES to point at
    that class (not ``DiffusionSampler``, which is a noise-schedule
    utility), and ``construct_model`` for the ``diffusion`` family
    calls UNet2DConditionModel with engiopt's canonical kwargs. The
    integration: every section-4 check passes against the real file.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST

    report = validate(
        diffusion_2d_cond_path, contract=ALGORITHM_MANIFEST["diffusion_2d_cond"]
    )
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail
    assert report.checkpoint.ok, report.checkpoint.detail
    _assert_upstream_honours_its_contracts(report)


@pytest.mark.unit
def test_engiopt_gan_2d_passes_all_four_via_family_aware_construct(
    gan_2d_path: Path,
) -> None:
    """Positive: gan_2d also honours all four contracts after PR 4.6.

    Before PR 4.6, ``check_signature`` and ``check_checkpoint`` inlined
    the cgan-shaped ``model_cls(latent_dim, n_conds, design_shape)``
    call. For gan_2d's ``Generator(latent_dim, design_shape)`` that
    raised ``TypeError: unexpected keyword argument 'n_conds'`` -- so
    contracts 2 + 3 always failed even on the canonical engiopt source.

    Now ``construct_model`` dispatches by ``contract.family`` ("gan"
    here), and the same engiopt source passes every section-4 check.
    This is the headline assertion PR 4.6 unlocks.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST

    report = validate(gan_2d_path, contract=ALGORITHM_MANIFEST["gan_2d"])
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail
    assert report.checkpoint.ok, report.checkpoint.detail
    _assert_upstream_honours_its_contracts(report)


@pytest.mark.unit
def test_validate_with_module_returns_imported_module(
    engiai_cgan_template_path: Path,
) -> None:
    """The public helper returns the same passing report AND the module.

    Lets a caller run extra checks (e.g. a forward pass) on the module
    without re-importing -- and re-executing -- the candidate file.
    """
    report, mod = validate_with_module(engiai_cgan_template_path)
    assert report.ok
    assert mod is not None
    # The module is the real imported candidate: its `Generator` alias resolves.
    assert isinstance(getattr(mod, "Generator", None), type)


@pytest.mark.unit
def test_validate_with_module_returns_none_module_on_import_failure(
    tmp_path: Path,
) -> None:
    """On an import failure the module is None and the report carries the error."""
    dst = tmp_path / "raises_on_import.py"
    dst.write_text("raise RuntimeError('intentional import failure')\n")

    report, mod = validate_with_module(dst)
    assert mod is None
    assert not report.ok
    assert "import_error" in report.extras


@pytest.mark.unit
def test_missing_generator_symbol_fails_symbol(
    cgan_cnn_2d_path: Path, tmp_path: Path
) -> None:
    """Negative: renaming the class without keeping an alias breaks contract 1.

    The skeleton-design rule from the DCGAN spike (option A″ in section 6 of
    extension_report.pdf) explicitly calls for a `Generator = NetG` alias when
    the runtime file uses a renamed class. Removing the class name entirely
    is the same failure mode in disguise.
    """
    dst = tmp_path / "no_generator.py"
    _copy_with_substitution(
        cgan_cnn_2d_path,
        dst,
        "class Generator(nn.Module):",
        "class _NotGenerator(nn.Module):",
    )
    # Also retarget the only other in-file reference, otherwise the file
    # itself can't import.
    dst.write_text(
        dst.read_text().replace("generator = Generator(", "generator = _NotGenerator(")
    )

    report = validate(dst)
    assert not report.symbol.ok
    assert "Generator" in report.symbol.detail


@pytest.mark.unit
def test_wrong_constructor_signature_fails_signature(
    cgan_cnn_2d_path: Path, tmp_path: Path
) -> None:
    """Negative: dropping the `n_conds` kwarg breaks contract 2.

    This is the exact failure mode the spike found when a model wrote
    an unconditional Generator under a conditional contract.
    """
    dst = tmp_path / "wrong_sig.py"
    _copy_with_substitution(
        cgan_cnn_2d_path,
        dst,
        "def __init__(\n        self,\n        latent_dim: int,\n        n_conds: int,\n        design_shape: tuple[int, int],",
        "def __init__(\n        self,\n        latent_dim: int,\n        design_shape: tuple[int, int],",
    )

    report = validate(dst)
    assert report.symbol.ok  # class still imports
    assert not report.signature.ok
    assert (
        "n_conds" in report.signature.detail or "TypeError" in report.signature.detail
    )


@pytest.mark.unit
def test_missing_checkpoint_key_fails_checkpoint(
    cgan_cnn_2d_path: Path, tmp_path: Path
) -> None:
    """Negative: B8 saving under a non-canonical key breaks contract 3.

    The class round-trip part of the check still passes (we run our own
    save+load); the source-grep part catches the violation. This is the
    DCGAN spike's gpt-5.4 seed-2 pattern -- trained model, broken
    cross-file contract.
    """
    dst = tmp_path / "wrong_ckpt_key.py"
    _copy_with_substitution(
        cgan_cnn_2d_path,
        dst,
        '"generator": generator.state_dict()',
        '"net_g_state": generator.state_dict()',
    )
    # And remove the other "generator" key occurrence (artifact name uses
    # `_generator` which the regex also catches; we leave that alone so
    # contract 4 stays green).
    text = dst.read_text()
    text = text.replace(
        'th.save(ckpt_gen, "generator.pth")', 'th.save(ckpt_gen, "net_g.pth")'
    )
    dst.write_text(text)

    report = validate(dst)
    assert report.symbol.ok
    assert report.signature.ok
    assert not report.checkpoint.ok
    assert "generator" in report.checkpoint.detail.lower()


@pytest.mark.unit
def test_docstring_mentioning_generator_key_does_not_satisfy_checkpoint(
    cgan_cnn_2d_path: Path, tmp_path: Path
) -> None:
    """Negative: a docstring mentioning the "generator" key isn't enough.

    Guards against the false positive the Copilot review flagged on the
    initial PR: the previous regex-based source check would match the
    literal string `"generator"` in a docstring, comment, or log message,
    so a candidate could rename the actual dict key (real contract
    violation) while keeping a textual mention and still pass contract 3.

    The AST-based check looks specifically at `ast.Dict` keys, so this
    file -- which only mentions the key in prose -- must fail.
    """
    dst = tmp_path / "docstring_only.py"
    text = cgan_cnn_2d_path.read_text()
    # Rename the real dict key so the AST walk has nothing to find.
    text = text.replace(
        '"generator": generator.state_dict()',
        '"net_g_state": generator.state_dict()',
    )
    # Append a throwaway function whose docstring mentions the literal
    # `"generator"` key in prose. Goes at the end so `from __future__`
    # imports stay at the top of the module.
    text = text + (
        "\n\n"
        "def _checkpoint_docstring():\n"
        '    """The trained model is stored under the "generator" key."""\n'
    )
    dst.write_text(text)

    report = validate(dst)
    assert report.symbol.ok
    assert report.signature.ok
    assert not report.checkpoint.ok
    # Detail mentions either torch.save or "generator" -- the stricter
    # check now anchors on the save call, not on any dict-literal mention.
    assert (
        "torch.save" in report.checkpoint.detail.lower()
        or "generator" in report.checkpoint.detail.lower()
    )


@pytest.mark.unit
def test_missing_artifact_name_fails_artifact_name(
    engiai_cgan_template_path: Path, tmp_path: Path
) -> None:
    """Negative: renaming the wandb artifact's `_generator` suffix breaks contract 4."""
    dst = tmp_path / "wrong_artifact.py"
    text = engiai_cgan_template_path.read_text()
    # Strip every occurrence of the canonical `_generator` artifact name
    # (the cgan_cnn_2d source has it as part of f"{args.problem_id}_{args.algo}_generator").
    # We replace the literal `_generator` -> `_net_g` only inside the
    # f-string used by wandb.Artifact; the rest of the file's references
    # to the class name `Generator` and the dict key `"generator"` are
    # left intact so contracts 1 and 3 still pass.
    text = text.replace(
        'wandb.Artifact(f"{args.problem_id}_{args.algo}_generator"',
        'wandb.Artifact(f"{args.problem_id}_{args.algo}_netg"',
    )
    dst.write_text(text)

    report = validate(dst)
    assert report.symbol.ok
    assert report.signature.ok
    # Contract 3 still passes because the dict-key "generator" is unchanged.
    assert report.checkpoint.ok
    assert not report.artifact_name.ok


@pytest.mark.unit
def test_unsaved_dict_with_generator_key_does_not_satisfy_checkpoint(
    cgan_cnn_2d_path: Path, tmp_path: Path
) -> None:
    """Negative: a stray ``{"generator": ...}`` dict that never flows into ``torch.save`` isn't enough.

    Guards against the second-round false positive Copilot's PR review
    flagged on contract 3: the previous AST check accepted any dict
    literal in the file with a ``"generator"`` key, even if that dict was
    unrelated to the checkpoint and never passed to ``torch.save``. The
    tightened helper ties the key check to the first arg of a
    ``torch.save`` call (inline dict, or a variable assigned to a dict
    literal earlier in the module), so a stray reference must fail.
    """
    dst = tmp_path / "stray_dict_only.py"
    text = cgan_cnn_2d_path.read_text()
    # Rename the real saved dict key so the actual torch.save call no
    # longer persists a "generator" key.
    text = text.replace(
        '"generator": generator.state_dict()',
        '"net_g_state": generator.state_dict()',
    )
    # Append a stray dict that mentions "generator" as a key but is never
    # saved -- its job is to demonstrate that the previous looser check
    # would falsely accept this file.
    text = text + (
        "\n\n"
        "# Stray reference dict, never passed to torch.save.\n"
        '_unrelated_metadata = {"generator": "DCGAN reference for citation"}\n'
    )
    dst.write_text(text)

    report = validate(dst)
    assert report.symbol.ok
    assert report.signature.ok
    assert not report.checkpoint.ok
    assert "torch.save" in report.checkpoint.detail.lower() or (
        "generator" in report.checkpoint.detail.lower()
    )


@pytest.mark.unit
def test_inline_torch_save_with_generator_dict_satisfies_checkpoint(
    engiai_cgan_template_path: Path, tmp_path: Path
) -> None:
    """Positive: inline ``torch.save({"generator": ...}, ...)`` should satisfy contract 3.

    engiopt's canonical file uses the variable-bound pattern
    (``ckpt_gen = {...}; th.save(ckpt_gen, ...)``). This test covers the
    inline variant -- the helper should accept both shapes since both
    end up persisting a dict with the ``"generator"`` key.
    """
    dst = tmp_path / "inline_save.py"
    text = engiai_cgan_template_path.read_text()
    # Rewrite the B8 block to use an inline save instead of a variable.
    text = text.replace(
        "ckpt_gen = {\n"
        '                        "epoch": epoch,\n'
        '                        "batches_done": batches_done,\n'
        '                        "generator": generator.state_dict(),\n'
        '                        "optimizer_generator": optimizer_generator.state_dict(),\n'
        '                        "loss": g_loss.item(),\n'
        "                    }",
        "ckpt_gen = None",  # placeholder so the variable still exists
    )
    text = text.replace(
        'th.save(ckpt_gen, "generator.pth")',
        'th.save({"generator": generator.state_dict()}, "generator.pth")',
    )
    dst.write_text(text)

    report = validate(dst)
    assert report.symbol.ok
    assert report.signature.ok
    assert report.checkpoint.ok


@pytest.mark.unit
def test_seed_alias_on_wrong_artifact_does_not_satisfy_artifact_name(
    engiai_cgan_template_path: Path, tmp_path: Path
) -> None:
    """Negative: a seed alias on a non-generator artifact isn't enough.

    Guards against the data-flow gap Copilot's PR review flagged on
    contract 4: the previous AST helper found a `_generator`
    `wandb.Artifact(...)` call and a `wandb.log_artifact(..., aliases=
    [seed_...])` call *independently*, so a candidate could log the
    generator artifact without an alias and tag a different artifact
    (e.g. the discriminator) with the seed alias. Under the previous
    check that file would falsely pass contract 4 even though the
    eval companion would then fail to resolve the seed-tagged version
    of the generator artifact.

    The tightened helper tracks the variable bound to each
    ``wandb.Artifact(..._generator...)`` call and only counts seed
    aliases on ``log_artifact`` calls whose first arg refers to that
    specific variable (or inlines a generator Artifact directly).
    """
    dst = tmp_path / "alias_on_wrong_artifact.py"
    text = engiai_cgan_template_path.read_text()
    # Strip the seed alias from the generator log_artifact call; leave
    # the discriminator's log_artifact call (still has its seed alias)
    # exactly as-is. The generator artifact is now logged WITHOUT an
    # alias, so contract 4 must fail.
    text = text.replace(
        'wandb.log_artifact(artifact_gen, aliases=[f"seed_{args.seed}"])',
        "wandb.log_artifact(artifact_gen)",
    )
    dst.write_text(text)

    report = validate(dst)
    assert report.symbol.ok
    assert report.signature.ok
    assert report.checkpoint.ok
    assert not report.artifact_name.ok
    # Detail mentions either the linked-alias requirement or seed.
    detail = report.artifact_name.detail.lower()
    assert "seed" in detail or "aliases" in detail


@pytest.mark.unit
def test_inline_log_artifact_with_inline_generator_satisfies_artifact_name(
    engiai_cgan_template_path: Path, tmp_path: Path
) -> None:
    """Positive: ``wandb.log_artifact(wandb.Artifact(..._generator...), aliases=[seed_...])`` works.

    engiopt's canonical file uses the variable-bound shape
    (``artifact_gen = wandb.Artifact(...); wandb.log_artifact(artifact_gen,
    ...)``). This test covers the inline variant, where the Artifact is
    constructed directly inside the log_artifact call.
    """
    dst = tmp_path / "inline_log_artifact.py"
    text = engiai_cgan_template_path.read_text()
    # Replace the four-line `artifact_gen = ...` + `add_file` + `log_artifact`
    # block with a single inline `log_artifact(wandb.Artifact(...), aliases=...)`
    # call. Drop the add_file call to keep the rewrite mechanical (the test
    # asserts contract 4, not file presence).
    text = text.replace(
        'artifact_gen = wandb.Artifact(f"{args.problem_id}_{args.algo}_generator", type="model")\n'
        '                        artifact_gen.add_file("generator.pth")',
        "",
    )
    text = text.replace(
        'wandb.log_artifact(artifact_gen, aliases=[f"seed_{args.seed}"])',
        'wandb.log_artifact(wandb.Artifact(f"{args.problem_id}_{args.algo}_generator", type="model"), '
        'aliases=[f"seed_{args.seed}"])',
    )
    dst.write_text(text)

    report = validate(dst)
    assert report.symbol.ok
    assert report.signature.ok
    assert report.checkpoint.ok
    assert report.artifact_name.ok, report.artifact_name.detail


@pytest.mark.unit
def test_non_wandb_artifact_call_does_not_satisfy_artifact_name(tmp_path: Path) -> None:
    """Negative: Artifact / log_artifact methods on a non-wandb receiver don't count.

    Guards against the namespace-confusion gap Copilot's PR review flagged:
    the previous AST helper matched any ``.Artifact(...)`` or
    ``.log_artifact(...)`` attribute call regardless of the receiver, so
    a ``foo.Artifact("x_generator")`` call on some unrelated namespace
    would falsely satisfy contract 4 even though the eval companion
    looks up the artifact via ``wandb`` specifically.

    The tightened helper scans ``import wandb [as <alias>]`` statements
    and only matches calls whose receiver is bound to the wandb module.
    """
    dst = tmp_path / "non_wandb.py"
    dst.write_text(
        '"""Candidate that uses a non-wandb namespace for Artifact / log_artifact."""\n'
        "\n"
        "import torch  # noqa: F401\n"
        "\n"
        "\n"
        "class _FakeWandb:\n"
        "    def Artifact(self, name, **kwargs):\n"
        "        return self\n"
        "\n"
        "    def log_artifact(self, artifact, **kwargs):\n"
        "        return self\n"
        "\n"
        "\n"
        "foo = _FakeWandb()\n"
        "\n"
        "\n"
        "class Generator:\n"
        "    def __init__(self, latent_dim, n_conds, design_shape):\n"
        "        pass\n"
        "\n"
        "    def state_dict(self):\n"
        "        return {}\n"
        "\n"
        "    def load_state_dict(self, sd):\n"
        "        pass\n"
        "\n"
        "\n"
        "# Contracts 3 satisfied: a real torch.save call with a dict literal\n"
        '# whose "generator" key flows in via single-assignment binding.\n'
        "if False:  # pragma: no cover - unreachable but AST-visible\n"
        '    _ckpt = {"generator": None}\n'
        '    torch.save(_ckpt, "noop.pth")\n'
        "    # Contract 4 would falsely pass under the previous looser check\n"
        "    # because attribute names match. The tightened check requires the\n"
        "    # receiver to be wandb, which `foo` is not.\n"
        '    artifact = foo.Artifact(f"{problem_id}_{algo}_generator")\n'
        '    foo.log_artifact(artifact, aliases=[f"seed_{seed}"])\n'
    )

    report = validate(dst)
    assert report.symbol.ok
    assert report.signature.ok
    assert report.checkpoint.ok
    assert not report.artifact_name.ok


@pytest.mark.unit
def test_comments_mentioning_artifact_patterns_do_not_satisfy_artifact_name(
    tmp_path: Path,
) -> None:
    """Negative: comment / docstring mentions of `_generator` and `seed_{...}` don't pass.

    Guards against the false positive Copilot's PR review flagged on
    contract 4: the previous source-level regex would match the patterns
    anywhere in the file (comments, docstrings, unrelated string
    literals), so a candidate could fail to log a wandb artifact at all
    while still passing the contract.

    The AST-based check looks specifically for `wandb.Artifact(...)` and
    `wandb.log_artifact(..., aliases=[...])` call sites, so a synthetic
    file that mentions both patterns only in prose must fail.
    """
    dst = tmp_path / "comments_only.py"
    dst.write_text(
        '"""Module docstring mentions _generator and seed_{seed} patterns."""\n'
        "\n"
        "import torch  # noqa: F401\n"
        "\n"
        '# Comments referencing wandb.Artifact("foo_generator") and\n'
        "# wandb.log_artifact(..., aliases=[f'seed_{seed}']) -- the file\n"
        "# mentions both patterns in prose but neither call is real.\n"
        "\n"
        "\n"
        "class Generator:\n"
        "    def __init__(self, latent_dim, n_conds, design_shape):\n"
        "        pass\n"
        "\n"
        "    def state_dict(self):\n"
        "        return {}\n"
        "\n"
        "    def load_state_dict(self, sd):\n"
        "        pass\n"
        "\n"
        "\n"
        "# Satisfy contract 3 (a torch.save call persisting a dict with\n"
        '# a "generator" key) so the upstream checks pass and the test\n'
        "# isolates contract 4's behavior. The save is unreachable\n"
        "# because of the earlier raise-free top-level guard below.\n"
        "if False:  # pragma: no cover - keeps torch.save off the exec hot path\n"
        '    _ckpt = {"generator": None}\n'
        '    torch.save(_ckpt, "noop.pth")\n'
    )

    report = validate(dst)
    assert report.symbol.ok
    assert report.signature.ok
    assert report.checkpoint.ok
    assert not report.artifact_name.ok
    assert "wandb" in report.artifact_name.detail.lower()


@pytest.mark.unit
def test_unimportable_file_fails_all(tmp_path: Path) -> None:
    """Negative: a candidate that raises at import time is fully failed.

    Mirrors the failure handling in the spike's verify.py: when import
    blows up, the three dynamic checks (symbol / signature / checkpoint)
    are marked failed without exception, an `import_error` traceback is
    surfaced in `extras`, and the overall report is `ok=False`. The
    static `artifact_name` check still runs because it walks the AST
    directly -- here we plant unreachable but syntactically-valid
    `wandb.Artifact(...)` / `wandb.log_artifact(...)` calls behind the
    raise so the AST walk sees real call sites and the static check
    stays green, confirming the static and dynamic paths are decoupled.
    """
    dst = tmp_path / "broken.py"
    dst.write_text(
        "raise RuntimeError('intentional contract-validator test failure')\n"
        "# Code below never executes (the raise short-circuits the module),\n"
        "# but ast.parse still sees the calls -- the static contract-4\n"
        "# check verifies it walks the AST independently of the dynamic\n"
        "# checks failing.\n"
        "import wandb  # noqa: F401\n"
        'artifact = wandb.Artifact(f"{problem_id}_{algo}_generator", type="model")\n'
        'wandb.log_artifact(artifact, aliases=[f"seed_{args.seed}"])\n'
    )

    report = validate(dst)
    assert not report.symbol.ok
    assert not report.signature.ok
    assert not report.checkpoint.ok
    assert report.artifact_name.ok  # static AST walk, unaffected by import failure
    assert not report.ok
    assert "import_error" in report.extras
    # Each ContractResult's `name` matches the field it lives in, so
    # consumers iterating `(r.name, r.ok)` over the report (and the
    # CLI's print loop) get the contract identity right. This guards
    # against a regression to a single shared ContractResult(name="import")
    # bound to all three dynamic fields, which was the original failure
    # mode Copilot's PR review flagged.
    assert report.symbol.name == "symbol"
    assert report.signature.name == "signature"
    assert report.checkpoint.name == "checkpoint"
    assert report.artifact_name.name == "artifact_name"


# ---------------------------------------------------------------------------
# Contract-driven path (PR 2): the same checks parameterised on a
# synthetic, non-default AlgorithmContract that picks a different class
# name and a different wandb model_type. Until other engiopt families
# wire in, the cgan_cnn_2d contract is exercised everywhere by default;
# these tests prove the new contract argument actually flows through and
# the hard-coded "Generator" / "generator" strings have been removed.
# ---------------------------------------------------------------------------


def _synthetic_cgan_contract(
    algo: str = "fake_cgan", class_name: str = "MyGen", model_type: str = "mygen"
) -> AlgorithmContract:
    """A self-contained cGAN-family contract pointing at a custom class
    and model_type. Lets us assert against tailored error messages
    without depending on engiopt source.
    """
    return AlgorithmContract(
        algo=algo,
        family="cgan",
        model_types=(model_type, "discriminator"),
        class_names={model_type: class_name, "discriminator": "Discriminator"},
        primary_model_type=model_type,
    )


@pytest.mark.unit
def test_default_contract_is_cgan_cnn_2d() -> None:
    """Sanity: the module-level default IS the cgan_cnn_2d contract.

    Guards against an upgrade that swaps the manifest entry's identity
    and breaks every caller that depends on the implicit default.
    """
    assert DEFAULT_CONTRACT.algo == "cgan_cnn_2d"
    assert DEFAULT_CONTRACT.family == "cgan"
    assert DEFAULT_CONTRACT.primary_model_type == "generator"
    assert DEFAULT_CONTRACT.class_names["generator"] == "Generator"


@pytest.mark.unit
def test_artifact_check_uses_contract_primary_model_type() -> None:
    """``check_artifact_name`` looks for the contract's primary_model_type suffix.

    A candidate that logs ``..._mygen`` instead of ``..._generator``
    satisfies a contract whose primary_model_type is ``"mygen"`` -- and,
    crucially, the same source FAILS the default cgan_cnn_2d contract
    (which is looking for ``_generator``). This is the load-bearing
    proof that the contract parameter actually drives the regex.
    """
    contract = _synthetic_cgan_contract(model_type="mygen", class_name="MyGen")
    src = (
        "import wandb  # noqa: F401\n"
        'art = wandb.Artifact(f"{problem_id}_{algo}_mygen", type="model")\n'
        'wandb.log_artifact(art, aliases=[f"seed_{seed}"])\n'
    )

    matches_custom = check_artifact_name(src, contract)
    assert matches_custom.ok, matches_custom.detail

    matches_default = check_artifact_name(src)  # cgan_cnn_2d, looks for _generator
    assert not matches_default.ok
    assert "_generator" in matches_default.detail


@pytest.mark.unit
def test_validate_routes_contract_through_all_four_checks(tmp_path: Path) -> None:
    """End-to-end: a candidate that uses the custom class+key passes the
    custom contract and fails the default. Verifies that ``contract=``
    threads through ``symbol``, ``signature``, ``checkpoint``, and
    ``artifact_name`` -- not just one of them.
    """
    contract = _synthetic_cgan_contract(model_type="mygen", class_name="MyGen")

    # A minimal candidate file that honours the *custom* contract: class
    # named MyGen, checkpoint key "mygen", artifact suffix _mygen.
    dst = tmp_path / "custom.py"
    dst.write_text(
        "import torch as th\n"
        "import torch.nn as nn\n"
        "import wandb  # noqa: F401\n"
        "\n"
        "class MyGen(nn.Module):\n"
        "    def __init__(self, latent_dim, n_conds, design_shape):\n"
        "        super().__init__()\n"
        "        self.lin = nn.Linear(latent_dim + n_conds, design_shape[0] * design_shape[1])\n"
        "    def forward(self, z, c):\n"
        "        return self.lin(th.cat([z, c], dim=1))\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    th.save({'mygen': MyGen(32, 4, (50, 100)).state_dict()}, '/tmp/m.pth')\n"
        "    art = wandb.Artifact(f'{problem_id}_{algo}_mygen', type='model')\n"
        "    wandb.log_artifact(art, aliases=[f'seed_{seed}'])\n"
    )

    # Under the custom contract, all four contracts pass.
    custom_report = validate(dst, contract=contract)
    assert custom_report.symbol.ok, custom_report.symbol.detail
    assert custom_report.signature.ok, custom_report.signature.detail
    assert custom_report.checkpoint.ok, custom_report.checkpoint.detail
    assert custom_report.artifact_name.ok, custom_report.artifact_name.detail
    assert custom_report.ok

    # Under the default cgan_cnn_2d contract (looking for "Generator" /
    # "generator" / "_generator"), the same file fails symbol/checkpoint/
    # artifact -- one failure per swapped name. Signature is skipped
    # (no Generator symbol).
    default_report = validate(dst)
    assert not default_report.symbol.ok
    assert "Generator" in default_report.symbol.detail
    assert not default_report.checkpoint.ok
    assert not default_report.artifact_name.ok
    assert not default_report.ok


@pytest.mark.unit
def test_validate_with_module_threads_contract(tmp_path: Path) -> None:
    """``validate_with_module`` accepts ``contract=`` the same way ``validate`` does."""
    contract = _synthetic_cgan_contract(model_type="netg", class_name="NetG")
    dst = tmp_path / "netg.py"
    dst.write_text(
        "import torch as th\n"
        "import torch.nn as nn\n"
        "import wandb  # noqa: F401\n"
        "\n"
        "class NetG(nn.Module):\n"
        "    def __init__(self, latent_dim, n_conds, design_shape):\n"
        "        super().__init__()\n"
        "        self.lin = nn.Linear(latent_dim + n_conds, design_shape[0] * design_shape[1])\n"
        "    def forward(self, z, c):\n"
        "        return self.lin(th.cat([z, c], dim=1))\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    th.save({'netg': NetG(32, 4, (50, 100)).state_dict()}, '/tmp/n.pth')\n"
        "    art = wandb.Artifact(f'{problem_id}_{algo}_netg', type='model')\n"
        "    wandb.log_artifact(art, aliases=[f'seed_{seed}'])\n"
    )

    report, mod = validate_with_module(dst, contract=contract)
    assert mod is not None
    assert hasattr(mod, "NetG")
    assert report.ok


# ---------------------------------------------------------------------------
# Problem-driven path (PR 3): ``problem=`` overrides the default
# (n_conds, design_shape) source. Until PR 4+ ports gan_2d / diffusion
# to non-beams2d problems, these tests construct a synthetic problem to
# show the parameter actually threads through into the
# constructor-kwargs of check_signature / check_checkpoint.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_default_problem_is_beams2d() -> None:
    """Sanity: the module-level default IS the beams2d problem."""
    assert DEFAULT_PROBLEM.problem_id == "beams2d"
    assert DEFAULT_PROBLEM.design_shape == (50, 100)
    assert DEFAULT_PROBLEM.n_conds == 4


@pytest.mark.unit
def test_validate_uses_problem_shape_facts_by_default(tmp_path: Path) -> None:
    """When ``problem=`` is passed without explicit n_conds/design_shape,
    the contract's values are used as defaults. A candidate whose
    Generator only accepts the photonics2d shape (120x120, 3 conds) is
    validated against photonics2d and fails against beams2d.
    """
    photonics2d = ProblemContract(
        problem_id="photonics2d",
        design_shape=(120, 120),
        n_conds=3,
    )
    # Generator hard-codes the photonics2d shape -- so it rejects
    # cgan_cnn_2d's (50, 100, n_conds=4) at construction time.
    dst = tmp_path / "photonics_gen.py"
    dst.write_text(
        "import torch as th\n"
        "import torch.nn as nn\n"
        "import wandb  # noqa: F401\n"
        "\n"
        "class Generator(nn.Module):\n"
        "    def __init__(self, latent_dim, n_conds, design_shape):\n"
        "        super().__init__()\n"
        "        # Strict: only constructs for photonics2d's shape.\n"
        "        assert design_shape == (120, 120), f'expected (120, 120), got {design_shape}'\n"
        "        assert n_conds == 3, f'expected 3 conds, got {n_conds}'\n"
        "        self.lin = nn.Linear(latent_dim + n_conds, 120 * 120)\n"
        "    def forward(self, z, c):\n"
        "        return self.lin(th.cat([z, c], dim=1))\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    th.save({'generator': Generator(32, 3, (120, 120)).state_dict()}, '/tmp/g.pth')\n"
        "    art = wandb.Artifact(f'{problem_id}_{algo}_generator', type='model')\n"
        "    wandb.log_artifact(art, aliases=[f'seed_{seed}'])\n"
    )

    # Under photonics2d, construction passes.
    photonics_report = validate(dst, problem=photonics2d)
    assert photonics_report.signature.ok, photonics_report.signature.detail
    assert photonics_report.checkpoint.ok, photonics_report.checkpoint.detail

    # Under the default (beams2d -> 4 conds, (50, 100)), construction fails.
    default_report = validate(dst)
    assert not default_report.signature.ok
    assert (
        "AssertionError" in default_report.signature.detail
        or "shape" in default_report.signature.detail.lower()
    )


@pytest.mark.unit
def test_explicit_kwargs_override_problem_defaults(tmp_path: Path) -> None:
    """Explicit ``n_conds=`` / ``design_shape=`` win over the problem's
    defaults. Lets the CLI's ``--n-conds`` / ``--design-shape`` flags
    keep their override semantics regardless of ``--problem``.
    """
    dst = tmp_path / "fixed.py"
    dst.write_text(
        "import torch as th\n"
        "import torch.nn as nn\n"
        "import wandb  # noqa: F401\n"
        "\n"
        "class Generator(nn.Module):\n"
        "    def __init__(self, latent_dim, n_conds, design_shape):\n"
        "        super().__init__()\n"
        "        assert design_shape == (10, 10), f'got {design_shape}'\n"
        "        self.lin = nn.Linear(latent_dim + n_conds, 100)\n"
        "    def forward(self, z, c):\n"
        "        return self.lin(th.cat([z, c], dim=1))\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    th.save({'generator': Generator(32, 1, (10, 10)).state_dict()}, '/tmp/g.pth')\n"
        "    art = wandb.Artifact(f'{problem_id}_{algo}_generator', type='model')\n"
        "    wandb.log_artifact(art, aliases=[f'seed_{seed}'])\n"
    )

    # design_shape=(10, 10) explicitly wins even though ``problem`` is
    # the default beams2d (would say (50, 100)).
    report = validate(dst, n_conds=1, design_shape=(10, 10))
    assert report.signature.ok, report.signature.detail


# ---------------------------------------------------------------------------
# check_signature / check_checkpoint surface unsupported-family errors
# cleanly (the integration between contract_validator and construct_model)
# ---------------------------------------------------------------------------


def _unsupported_family_contract() -> AlgorithmContract:
    """A surrogate-family contract that no handler implements.

    Every engiopt family that ships an algorithm today has a handler
    (cgan / vae / gan / diffusion / vqgan / pixelcnn). This fixture
    has retargeted three times: diffusion (PR 4 era) -> vqgan
    (PR 5) -> pixelcnn (PR 6/7) -> surrogate (PR 8, when pixelcnn
    landed). ``surrogate`` is a deliberate placeholder for
    "anything we haven't shipped yet"; it never matches a real
    engiopt family, so any retarget needed by a future PR amounts to
    swapping this string for a more specific upcoming family.
    """
    return AlgorithmContract(
        algo="fake_surrogate",
        family="surrogate",
        model_types=("model",),
        class_names={"model": "Sampler"},
        primary_model_type="model",
    )


class _DummyMod:
    """Stand-in for an imported module exposing the named class."""

    class Sampler:
        def __init__(self, **_: object) -> None:
            pass


@pytest.mark.unit
def test_check_signature_unsupported_family_returns_failed_result() -> None:
    """``construct_model`` raises ``NotImplementedError`` for diffusion;
    ``check_signature`` catches it and returns a failed ContractResult
    instead of bubbling the exception. Pins the integration so a future
    refactor can't silently swallow the error.
    """
    contract = _unsupported_family_contract()
    result = check_signature(
        _DummyMod, latent_dim=32, problem=DEFAULT_PROBLEM, contract=contract
    )
    assert not result.ok
    assert "NotImplementedError" in result.detail


@pytest.mark.unit
def test_check_checkpoint_unsupported_family_returns_failed_result() -> None:
    """Same as :func:`test_check_signature_unsupported_family_returns_failed_result`
    for :func:`check_checkpoint` (part-a construction also goes through
    ``construct_model``).
    """
    contract = _unsupported_family_contract()
    result = check_checkpoint(
        _DummyMod, src="", latent_dim=32, problem=DEFAULT_PROBLEM, contract=contract
    )
    assert not result.ok
    assert "NotImplementedError" in result.detail


# ---------------------------------------------------------------------------
# T6 v2: the validate path is agent-contract-aware (PR4b). A candidate that
# declares its OWN interface is built + probed through the SAME adapter the eval
# path uses -- the standardized (latent_dim, n_conds, design_shape) constructor,
# its declared checkpoint key, its conditioning layout, and a name-bound sample().
# ---------------------------------------------------------------------------
# A GENUINELY non-cgan candidate: novel family (cvae_flat, no FamilyHandler), FLAT
# conditioning (forward's th.cat crashes on a spatial (B, n_conds, 1, 1) tensor), a
# non-'generator' checkpoint key ('net'), and a `conditions`-spelled sample(). None of
# these could be built/probed under the cgan registry contract.
_V2_AGENT_CANDIDATE = """
import torch as th
from torch import nn

CONTRACT = {
    "family": "cvae_flat",
    "model_class": "CVAE",
    "conditioning_layout": "flat_2d",
    "checkpoint_filename": "weights.pth",
    "checkpoint_key": "net",
    "artifact_suffix": "model",
    "sample_args": ["model", "conditions", "n_samples", "latent_dim", "design_shape", "device"],
    "latent_dim": 8,
}


class CVAE(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.design_shape = tuple(design_shape)
        self.dec = nn.Linear(latent_dim + n_conds, design_shape[0] * design_shape[1])

    def forward(self, z, c):  # z (B, latent), c (B, n_conds) FLAT -- crashes if spatial
        x = th.cat([z, c], dim=1)
        return th.sigmoid(self.dec(x)).view(z.shape[0], *self.design_shape)


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    z = th.randn(n_samples, latent_dim, device=device)
    with th.no_grad():
        return model(z, conditions)


def _checkpoint(model, path):
    th.save({"net": model.state_dict()}, path)  # saves under the declared key
"""


@pytest.mark.unit
def test_agent_declared_candidate_passes_v2_checks(tmp_path: Path) -> None:
    """Under its agent-declared contract, a novel-family candidate passes the
    build-based checks (signature / checkpoint) + the routed, name-bound sample check --
    none of which would work under the cgan registry contract."""
    dst = tmp_path / "cvae_flat_candidate.py"
    dst.write_text(_V2_AGENT_CANDIDATE)
    contract = resolve_algorithm_contract(_V2_AGENT_CANDIDATE, algorithm="cgan_cnn_2d")
    assert contract is not None and contract.agent_declared

    report, mod = validate_with_module(dst, contract=contract)
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail  # built via agent constructor
    assert report.checkpoint.ok, report.checkpoint.detail  # round-trips under key 'net'

    # check_sample routes flat conditioning + binds the `conditions` arg by name; a
    # spatial layout or positional call would crash forward's th.cat -> not ok.
    assert mod is not None
    sample = check_sample(mod, problem=DEFAULT_PROBLEM, contract=contract)
    assert sample.ok, sample.detail


@pytest.mark.unit
def test_flat_candidate_fails_sample_under_spatial_layout(tmp_path: Path) -> None:
    """Sanity: the SAME flat candidate, probed under a spatial_4d (cgan) contract,
    fails the sample check -- its flat forward's th.cat crashes on (B, n_conds, 1, 1).
    So it is the DECLARED conditioning_layout, not a lenient check, that makes the v2
    candidate validate. (A cgan-family contract pointing at CVAE isolates the layout
    from the class-lookup / build, which both succeed for this constructor.)"""
    dst = tmp_path / "cvae_flat_candidate.py"
    dst.write_text(_V2_AGENT_CANDIDATE)
    _report, mod = validate_with_module(dst, contract=DEFAULT_CONTRACT)
    assert mod is not None
    spatial_contract = AlgorithmContract(
        algo="cgan_cnn_2d",
        family="cgan",  # spatial_4d layout, construct_model builds CVAE fine
        model_types=("generator",),
        class_names={"generator": "CVAE"},
        primary_model_type="generator",
    )
    sample = check_sample(mod, problem=DEFAULT_PROBLEM, contract=spatial_contract)
    assert not sample.ok
    assert "raised" in sample.detail  # forward's th.cat dim-mismatch, not a skip
