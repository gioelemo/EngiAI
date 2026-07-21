"""Tests for the functional-track SAMPLE contract (``check_sample``) and the
``require_sample`` gate on ``validate_training_script``.

``check_sample`` builds a tiny untrained model and runs the agent-authored
top-level ``sample()`` on a 2-sample CPU forward, asserting the output is
``(n, *design_shape)`` in ``[0, 1]`` -- catching the dominant functional-track
failure (wrong output shape/space) cheaply, before the local-dryrun subprocess.
The gate is off by default, so the canonical track's check set is unchanged.
"""

from __future__ import annotations

import pytest

from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST
from benchmarks.shared.contract_validator import _import_candidate, check_sample
from benchmarks.shared.problem_contracts import PROBLEM_MANIFEST

_CONTRACT = ALGORITHM_MANIFEST["cgan_cnn_2d"]
_PROBLEM = PROBLEM_MANIFEST["beams2d"]  # design_shape (50, 100), n_conds 4

# A minimal cgan-constructable Generator: construct_model passes
# (latent_dim, n_conds, design_shape); a single param makes a real state_dict.
_GEN = """
import numpy as np
import torch as th
from torch import nn


class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.design_shape = tuple(design_shape)
        self.lin = nn.Linear(latent_dim + n_conds, 8)
"""

_SAMPLE_OK = """

def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    return np.full((n_samples, *design_shape), 0.5, dtype=float)
"""

_SAMPLE_TENSOR = """

def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    return th.full((n_samples, *design_shape), 0.5)
"""

_SAMPLE_BAD_SHAPE = """

def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    return np.zeros((n_samples, 7, 7), dtype=float)
"""

_SAMPLE_OUT_OF_RANGE = """

def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    return np.full((n_samples, *design_shape), 5.0, dtype=float)
"""

_SAMPLE_RAISES = """

def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    raise ValueError("boom")
"""

_SAMPLE_NOT_CALLABLE = """

sample = 42
"""

# Generator whose __init__ raises -- to confirm a construction failure is reported
# as a construction error, not misattributed to sample().
_GEN_INIT_RAISES = """
import numpy as np
import torch as th
from torch import nn


class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        raise RuntimeError("bad init")
"""


def _mod(tmp_path, src):
    path = tmp_path / "cgan_cnn_2d_candidate.py"
    path.write_text(src)
    return _import_candidate(path)


def _check(tmp_path, src):
    return check_sample(_mod(tmp_path, src), problem=_PROBLEM, contract=_CONTRACT)


@pytest.mark.unit
def test_check_sample_passes_on_valid_numpy_output(tmp_path):
    result = _check(tmp_path, _GEN + _SAMPLE_OK)
    assert result.ok, result.detail
    assert "(2, 50, 100)" in result.detail


@pytest.mark.unit
def test_check_sample_passes_on_torch_tensor_output(tmp_path):
    result = _check(tmp_path, _GEN + _SAMPLE_TENSOR)
    assert result.ok, result.detail


@pytest.mark.unit
def test_check_sample_fails_when_sample_missing(tmp_path):
    result = _check(tmp_path, _GEN)
    assert not result.ok
    assert "no top-level callable `sample" in result.detail


@pytest.mark.unit
def test_check_sample_fails_when_sample_not_callable(tmp_path):
    result = _check(tmp_path, _GEN + _SAMPLE_NOT_CALLABLE)
    assert not result.ok
    assert "callable" in result.detail


@pytest.mark.unit
def test_check_sample_fails_on_wrong_shape(tmp_path):
    result = _check(tmp_path, _GEN + _SAMPLE_BAD_SHAPE)
    assert not result.ok
    assert "shape" in result.detail.lower()


@pytest.mark.unit
def test_check_sample_fails_on_out_of_range(tmp_path):
    result = _check(tmp_path, _GEN + _SAMPLE_OUT_OF_RANGE)
    assert not result.ok
    assert "[0, 1]" in result.detail


@pytest.mark.unit
def test_check_sample_fails_when_sample_raises(tmp_path):
    result = _check(tmp_path, _GEN + _SAMPLE_RAISES)
    assert not result.ok
    assert "raised" in result.detail
    assert "boom" in result.detail


@pytest.mark.unit
def test_check_sample_attributes_construction_error_to_construction(tmp_path):
    """A model __init__ failure is reported as a construction error, not as a
    misleading 'sample() raised'."""
    result = _check(tmp_path, _GEN_INIT_RAISES + _SAMPLE_OK)
    assert not result.ok
    assert "could not construct" in result.detail
    assert "bad init" in result.detail
    assert "sample() raised" not in result.detail


@pytest.mark.unit
def test_check_sample_fails_when_no_model_class(tmp_path):
    # sample() present but no Generator symbol to sample from.
    result = _check(tmp_path, "import numpy as np" + _SAMPLE_OK)
    assert not result.ok
    assert "Generator" in result.detail


# ---------------------------------------------------------------------------
# require_sample gate on validate_training_script
# ---------------------------------------------------------------------------


def _validate(tmp_path, src, **kwargs):
    from src.tools.training_code_gen import validate_training_script

    path = tmp_path / "cgan_cnn_2d_candidate.py"
    path.write_text(src)
    return validate_training_script.invoke(
        {"script_path": str(path), "run_local_dryrun": False, **kwargs}
    )


@pytest.mark.unit
def test_validate_no_sample_check_by_default(tmp_path):
    """Default (canonical) track does not add a `sample` check."""
    res = _validate(tmp_path, _GEN + _SAMPLE_OK)
    assert "sample" not in res["checks"]


@pytest.mark.unit
def test_validate_runs_sample_check_when_required(tmp_path):
    """require_sample=True adds a passing `sample` check for a valid sampler."""
    res = _validate(tmp_path, _GEN + _SAMPLE_OK, require_sample=True)
    assert "sample" in res["checks"]
    assert res["checks"]["sample"]["ok"], res["checks"]["sample"]["detail"]


@pytest.mark.unit
def test_validate_sample_check_fails_when_missing(tmp_path):
    """require_sample=True flags a candidate that never authored sample()."""
    res = _validate(tmp_path, _GEN, require_sample=True)
    assert "sample" in res["checks"]
    assert not res["checks"]["sample"]["ok"]
    assert "sample" in res["failed"]
    assert not res["success"]


@pytest.mark.unit
def test_diffusion_template_sample_produces_valid_designs():
    """The diffusion template's B9 ``sample()`` runs the reverse-denoising loop and
    returns ``(n, *design_shape)`` designs in ``[0, 1]`` that respond to conditioning.

    Uses a tiny UNet + short schedule (the ``num_timesteps`` kwarg the harness never
    passes) so it runs on CPU in seconds. Guards the reference sampler the diffusion
    functional tiers are graded against.
    """
    import importlib.util
    import sys
    from pathlib import Path

    th = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")

    tmpl = (
        Path(__file__).resolve().parents[2]
        / "benchmarks"
        / "problems"
        / "training_code_beams2d"
        / "templates"
        / "diffusion_2d_cond"
        / "diffusion_2d_cond.py"
    )
    spec = importlib.util.spec_from_file_location("difftmpl_undertest", tmpl)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Register so the module's @dataclass Args annotation resolution works under
    # `from __future__ import annotations` (file-loaded modules aren't in sys.modules).
    sys.modules["difftmpl_undertest"] = mod
    spec.loader.exec_module(mod)

    n_conds, h, w = 4, 16, 16
    model = diffusers.UNet2DConditionModel(
        sample_size=(h, w),
        in_channels=1,
        out_channels=1,
        cross_attention_dim=8,
        block_out_channels=(32, 64),
        norm_num_groups=8,
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        layers_per_block=1,
        transformer_layers_per_block=1,
        encoder_hid_dim=n_conds,
        only_cross_attention=True,
    )
    dev = th.device("cpu")

    def _designs(conds):
        # conditions arrive already routed to seq_3d = (n, 1, n_conds).
        # Seed identically before each call so the ONLY varying input is the
        # conditioning tensor. sample() draws unseeded noise (initial N(0, I) +
        # per-step noise), so without this the conditioning check below would be a
        # false guard -- any two calls differ on RNG alone, even a condition-blind
        # model.
        th.manual_seed(0)
        out = mod.sample(
            model,
            conds,
            n_samples=3,
            latent_dim=100,
            design_shape=(h, w),
            device=dev,
            num_timesteps=5,
        )
        return out.detach() if hasattr(out, "detach") else th.as_tensor(out)

    out = _designs(th.zeros((3, 1, n_conds)))
    assert tuple(out.shape) == (3, h, w)
    assert bool(th.isfinite(out).all())
    assert float(out.min()) >= 1e-3 - 1e-6
    assert float(out.max()) <= 1.0 + 1e-6
    # Determinism under a fixed seed: identical conditioning => identical output,
    # so any difference below is attributable to conditioning, not RNG.
    assert float((out - _designs(th.zeros((3, 1, n_conds)))).abs().mean()) == 0
    # Not condition-blind: with the noise held fixed, a different conditioning
    # tensor changes the output (so the degeneracy anti-cheat never falsely flags a
    # healthy conditional sampler).
    out1 = _designs(th.ones((3, 1, n_conds)))
    assert float((out - out1).abs().mean()) > 0
