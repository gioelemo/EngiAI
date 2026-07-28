"""Tests for the MMD-only eval path (``src.tools.mmd_eval``).

The MMD-only mode exists so problems whose per-design simulation is prohibitively
expensive (photonics2d) can still be graded: ``model_quality`` uses only ``mmd``,
which is simulation-free. These tests pin the two guarantees that make the swap
safe: (1) the ``mmd`` (and ``dpp``) it returns are byte-identical to what the full
``engiopt.metrics.metrics`` oracle would compute, and (2) the harness flag that
selects the mode parses as expected.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from gymnasium import spaces

from src.tools.mmd_eval import (
    MMD_ONLY_ENV_VAR,
    mmd_only_enabled,
    mmd_only_metrics,
)


class _BoxProblem:
    """Minimal stand-in for an engibench problem with a Box design space.

    photonics2d's design_space is a Box, so ``mmd_only_metrics`` takes the
    passthrough branch (no per-design flatten) -- exactly this shape.
    """

    def __init__(self, shape: tuple[int, int]) -> None:
        self.design_space = spaces.Box(low=0.0, high=1.0, shape=shape)


@pytest.mark.unit
def test_mmd_only_matches_engiopt_mmd_for_box_space():
    """MMD/DPP equal the engiopt primitives; sim metrics are NaN; schema intact."""
    from engiopt.metrics import dpp_diversity, mmd

    rng = np.random.default_rng(0)
    gen = rng.random((6, 4, 5), dtype=np.float64)
    ds = rng.random((6, 4, 5), dtype=np.float64)
    sigma = 10.0

    out = mmd_only_metrics(_BoxProblem((4, 5)), gen, ds, sigma)

    # Same value the full oracle computes (metrics.metrics calls the identical
    # mmd()/dpp_diversity() on the same arrays for a non-Dict space).
    assert out["mmd"] == pytest.approx(float(mmd(gen, ds, sigma=sigma)), rel=0, abs=0)
    assert out["dpp"] == pytest.approx(
        float(dpp_diversity(gen, sigma=sigma)), rel=0, abs=0
    )
    assert out["mmd"] > 0
    # Simulation-derived metrics are dropped (NaN), not fabricated.
    for k in ("iog", "cog", "fog", "viol"):
        assert math.isnan(out[k])
    # Full six-key lowercase schema (so downstream CSV/return keying is unchanged).
    assert set(out) == {"iog", "cog", "fog", "mmd", "dpp", "viol"}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        (" 1 ", True),
        ("0", False),
        ("", False),
        ("no", False),
        ("false", False),
    ],
)
def test_mmd_only_enabled_parsing(monkeypatch, value, expected):
    monkeypatch.setenv(MMD_ONLY_ENV_VAR, value)
    assert mmd_only_enabled() is expected


@pytest.mark.unit
def test_mmd_only_enabled_unset_is_false(monkeypatch):
    """Default (flag unset) is full-metric mode -- beams2d is unaffected."""
    monkeypatch.delenv(MMD_ONLY_ENV_VAR, raising=False)
    assert mmd_only_enabled() is False
