"""Shared pytest fixtures for tests/test_benchmarks/.

Engiopt algorithm source-file fixtures are declared here so multiple
test files (test_contract_validator.py, test_family_handlers.py, and
any future per-family tests) share one canonical resolution path.
Pytest auto-discovers fixtures in ``conftest.py`` -- tests just
declare the fixture name as a parameter.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def _engiopt_algorithm_source(algo: str, file_name: str) -> Path:
    """Resolve ``engiopt/generators/<algo>/<file_name>`` from the installed package.

    The ``generators/`` level arrived with EngiOpt PR #75, which mirrored
    ``engibench/problems/<name>/``. The training files kept their names, so every
    fixture below resolves unchanged once the parent directory is right.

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
    candidate = Path(engiopt.__file__).parent / "generators" / algo / file_name
    if not candidate.exists():
        pytest.skip(f"engiopt generators/{algo}/{file_name} not found at {candidate}")
    return candidate


@pytest.fixture(scope="module")
def cgan_cnn_2d_path() -> Path:
    """Resolve the installed engiopt/cgan_cnn_2d/cgan_cnn_2d.py file."""
    return _engiopt_algorithm_source("cgan_cnn_2d", "cgan_cnn_2d.py")


@pytest.fixture(scope="module")
def gan_2d_path() -> Path:
    """Resolve the installed engiopt/gan_2d/gan_2d.py file."""
    return _engiopt_algorithm_source("gan_2d", "gan_2d.py")


@pytest.fixture(scope="module")
def diffusion_2d_cond_path() -> Path:
    """Resolve the installed engiopt/diffusion_2d_cond/diffusion_2d_cond.py file."""
    return _engiopt_algorithm_source("diffusion_2d_cond", "diffusion_2d_cond.py")


@pytest.fixture(scope="module")
def vqgan_path() -> Path:
    """Resolve the installed engiopt/vqgan/vqgan.py file."""
    return _engiopt_algorithm_source("vqgan", "vqgan.py")


@pytest.fixture(scope="module")
def cgan_cnn_3d_path() -> Path:
    """Resolve the installed engiopt/cgan_cnn_3d/cgan_cnn_3d.py file."""
    return _engiopt_algorithm_source("cgan_cnn_3d", "cgan_cnn_3d.py")


@pytest.fixture(scope="module")
def cgan_2d_path() -> Path:
    """Resolve the installed engiopt/cgan_2d/cgan_2d.py file."""
    return _engiopt_algorithm_source("cgan_2d", "cgan_2d.py")


@pytest.fixture(scope="module")
def gan_cnn_2d_path() -> Path:
    """Resolve the installed engiopt/gan_cnn_2d/gan_cnn_2d.py file."""
    return _engiopt_algorithm_source("gan_cnn_2d", "gan_cnn_2d.py")


@pytest.fixture(scope="module")
def cgan_vae_path() -> Path:
    """Resolve the installed engiopt/cgan_vae/cgan_vae.py file."""
    return _engiopt_algorithm_source("cgan_vae", "cgan_vae.py")


@pytest.fixture(scope="module")
def gan_1d_path() -> Path:
    """Resolve the installed engiopt/gan_1d/gan_1d.py file."""
    return _engiopt_algorithm_source("gan_1d", "gan_1d.py")


@pytest.fixture(scope="module")
def cgan_1d_path() -> Path:
    """Resolve the installed engiopt/cgan_1d/cgan_1d.py file."""
    return _engiopt_algorithm_source("cgan_1d", "cgan_1d.py")


@pytest.fixture(scope="module")
def gan_bezier_path() -> Path:
    """Resolve the installed engiopt/gan_bezier/gan_bezier.py file."""
    return _engiopt_algorithm_source("gan_bezier", "gan_bezier.py")


@pytest.fixture(scope="module")
def pixel_cnn_pp_2d_path() -> Path:
    """Resolve the installed engiopt/pixel_cnn_pp_2d/pixel_cnn_pp_2d.py file."""
    return _engiopt_algorithm_source("pixel_cnn_pp_2d", "pixel_cnn_pp_2d.py")


@pytest.fixture(scope="module")
def diffusion_1d_path() -> Path:
    """Resolve the installed engiopt/diffusion_1d/diffusion_1d.py file."""
    return _engiopt_algorithm_source("diffusion_1d", "diffusion_1d.py")


@pytest.fixture(scope="session")
def engiai_cgan_template_path() -> Path:
    """EngiAI's own cGAN template — the reference the ARTIFACT-NAME contract governs.

    Since EngiOpt PR #75 the upstream training scripts save through
    ``save_checkpoint_package(checkpoint_backend="hf")`` and never call
    ``wandb.Artifact``, so they can no longer demonstrate that convention. It is
    still load-bearing here: this template logs the artifacts, and
    ``functional_eval._download_checkpoint`` resolves them by that exact suffix.
    So the check moved from an engiopt contract to a harness one, and is exercised
    against the file that actually has to honour it.
    """
    candidate = (
        Path(__file__).parent.parent.parent
        / "benchmarks"
        / "problems"
        / "training_code_beams2d"
        / "templates"
        / "cgan_cnn_2d"
        / "cgan_cnn_2d.py"
    )
    if not candidate.exists():  # pragma: no cover - layout guard
        pytest.skip(f"EngiAI cGAN template not found at {candidate}")
    return candidate
