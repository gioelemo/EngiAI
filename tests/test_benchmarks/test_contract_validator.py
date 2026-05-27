"""Tests for benchmarks/problems/training_code_beams2d/contract_validator.py.

Positive case: engiopt's real `cgan_cnn_2d.py` -- the canonical contract
honouring file. All four section-4 contracts must pass.

Negative cases: derived from the positive file with a targeted single-
contract violation. Each test confirms that exactly the expected
contract fails while the others continue to pass (or, when an upstream
check fails, are skipped). The "import-fail" case exercises the
exception-handling path where all four checks are marked failed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.problems.training_code_beams2d.contract_validator import (
    BEAMS2D_DESIGN_SHAPE,
    BEAMS2D_LATENT_DIM,
    BEAMS2D_N_CONDS,
    validate,
)


@pytest.fixture(scope="module")
def cgan_cnn_2d_path() -> Path:
    """Resolve the installed engiopt/cgan_cnn_2d/cgan_cnn_2d.py file.

    Also force-loads ``engibench.utils.all_problems`` so its top-level
    ``BUILTIN_PROBLEMS = list_problems()`` initializer runs once in the
    test's own context. Without this, the first transitive import of
    that module from inside the validator's ``compile`` + ``exec`` chain
    raises ``AttributeError: __file__`` on Linux + Python 3.13.13 (the
    GitHub Actions hosted-runner combo). If even the direct import fails
    here, skip rather than fail -- the tests would surface confusing
    exec-time errors otherwise.
    """
    engiopt = pytest.importorskip("engiopt")
    try:
        import engibench.utils.all_problems  # noqa: F401
    except Exception as e:  # pragma: no cover - environment-specific guard
        pytest.skip(f"engibench.utils.all_problems is not importable: {e}")
    candidate = Path(engiopt.__file__).parent / "cgan_cnn_2d" / "cgan_cnn_2d.py"
    if not candidate.exists():
        pytest.skip(f"engiopt cgan_cnn_2d.py not found at {candidate}")
    return candidate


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


@pytest.mark.unit
def test_engiopt_cgan_cnn_2d_passes_all_four(cgan_cnn_2d_path: Path) -> None:
    """Positive: the canonical engiopt file honours all four contracts."""
    report = validate(cgan_cnn_2d_path)
    assert report.symbol.ok, report.symbol.detail
    assert report.signature.ok, report.signature.detail
    assert report.checkpoint.ok, report.checkpoint.detail
    assert report.artifact_name.ok, report.artifact_name.detail
    assert report.ok


@pytest.mark.unit
def test_validate_honors_custom_constructor_kwargs(cgan_cnn_2d_path: Path) -> None:
    """Sanity: per-problem overrides flow through to the signature check."""
    report = validate(
        cgan_cnn_2d_path,
        latent_dim=BEAMS2D_LATENT_DIM,
        n_conds=BEAMS2D_N_CONDS,
        design_shape=BEAMS2D_DESIGN_SHAPE,
    )
    assert report.ok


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
    assert "dict literal" in report.checkpoint.detail.lower()


@pytest.mark.unit
def test_missing_artifact_name_fails_artifact_name(
    cgan_cnn_2d_path: Path, tmp_path: Path
) -> None:
    """Negative: renaming the wandb artifact's `_generator` suffix breaks contract 4."""
    dst = tmp_path / "wrong_artifact.py"
    text = cgan_cnn_2d_path.read_text()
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
def test_unimportable_file_fails_all(tmp_path: Path) -> None:
    """Negative: a candidate that raises at import time is fully failed.

    Mirrors the failure handling in the spike's verify.py: when import
    blows up, the three dynamic checks (symbol / signature / checkpoint)
    are marked failed without exception, an `import_error` traceback is
    surfaced in `extras`, and the overall report is `ok=False`. The
    static `artifact_name` check still runs because it reads the source
    text directly -- here we plant a canonical f-string-shaped artifact
    name so the static check stays green, confirming the static and
    dynamic paths are decoupled.
    """
    dst = tmp_path / "broken.py"
    dst.write_text(
        "raise RuntimeError('intentional contract-validator test failure')\n"
        # The `}_generator"` substring matches `_ARTIFACT_NAME_RE`'s
        # canonical f-string-ending shape; `seed_{` matches the alias regex.
        'ARTIFACT_NAME_HINT = f"{args.problem_id}_{args.algo}_generator:seed_{args.seed}"\n'
    )

    report = validate(dst)
    assert not report.symbol.ok
    assert not report.signature.ok
    assert not report.checkpoint.ok
    assert report.artifact_name.ok  # static check, unaffected by import failure
    assert not report.ok
    assert "import_error" in report.extras
