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
