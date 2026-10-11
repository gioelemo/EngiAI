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


def _fake_metrics_csv(path: str, mmd: float) -> None:
    """Write a minimal same-schema eval CSV (what both eval paths produce)."""
    from pathlib import Path

    import pandas as pd

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "iog": None,
                "cog": None,
                "fog": None,
                "mmd": mmd,
                "dpp": 0.0,
                "viol": None,
                "seed": 3,
                "problem_id": "photonics2d",
                "model_id": "cgan_cnn_2d",
                "n_samples": 50,
                "sigma": 10.0,
            }
        ]
    ).to_csv(path, index=False)


@pytest.mark.unit
def test_evaluate_model_mmd_only_routes_in_process(tmp_path, monkeypatch):
    """With the flag set, canonical evaluate_model(cgan) runs run_mmd_only_eval
    IN-PROCESS and never touches the engiopt subprocess (which would time out on an
    expensive-simulation problem)."""
    import src.tools.evaluate_cgan_mmd_only as mmd_mod
    from src.tools import engiopt as eng

    monkeypatch.chdir(tmp_path)
    out = tmp_path / "sub" / "metrics.csv"  # non-existent parent on purpose
    calls = {"n": 0}

    def fake_mmd_eval(**kwargs):
        calls["n"] += 1
        _fake_metrics_csv(kwargs["output_csv"], mmd=0.9)
        return kwargs["output_csv"]

    def boom_subprocess(*_a, **_k):
        raise AssertionError("subprocess.run must NOT run in MMD-only mode")

    # evaluate_model imports subprocess lazily, so patch the module-level run.
    monkeypatch.setattr(mmd_mod, "run_mmd_only_eval", fake_mmd_eval)
    monkeypatch.setattr("subprocess.run", boom_subprocess)
    monkeypatch.setenv(MMD_ONLY_ENV_VAR, "1")

    res = eng.evaluate_model.invoke(
        {
            "problem_id": "photonics2d",
            "algorithm": "cgan_cnn_2d",
            "seed": 3,
            "output_csv": str(out),
        }
    )
    assert res["success"], res
    assert calls["n"] == 1
    assert res["metrics"]["MMD"] == pytest.approx(0.9)


@pytest.mark.unit
def test_evaluate_model_default_uses_subprocess(tmp_path, monkeypatch):
    """With the flag unset, canonical evaluate_model keeps the engiopt subprocess
    path -- run_mmd_only_eval is never invoked (beams2d behavior is unchanged)."""
    import types

    import src.tools.evaluate_cgan_mmd_only as mmd_mod
    from src.tools import engiopt as eng

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(MMD_ONLY_ENV_VAR, raising=False)
    out = tmp_path / "metrics.csv"

    def fake_subprocess_run(*_a, **_k):
        # The engiopt eval "runs" and writes the metrics CSV (its --output-csv arg).
        _fake_metrics_csv(str(out), mmd=0.5)
        return types.SimpleNamespace(returncode=0, stdout="ok", stderr="")

    def boom_mmd(**_k):
        raise AssertionError("run_mmd_only_eval must NOT run when the flag is unset")

    def fake_stage(**_k):
        # Upstream reads checkpoints from HuggingFace or a local directory, so the
        # canonical path now stages the W&B artifact as a local package first.
        # That is a network call; stub it the same way the subprocess is stubbed.
        pkg = tmp_path / "pkg"
        pkg.mkdir(exist_ok=True)
        return pkg

    monkeypatch.setattr("subprocess.run", fake_subprocess_run)
    monkeypatch.setattr(eng, "_stage_local_model_package", fake_stage)
    monkeypatch.setattr(mmd_mod, "run_mmd_only_eval", boom_mmd)

    res = eng.evaluate_model.invoke(
        {
            "problem_id": "beams2d",
            "algorithm": "cgan_cnn_2d",
            "seed": 3,
            "output_csv": str(out),
        }
    )
    assert res["success"], res
    assert res["metrics"]["MMD"] == pytest.approx(0.5)
