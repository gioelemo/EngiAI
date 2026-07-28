"""The ``TC_PROBLEM`` lever for the training-code plot/table/stats scripts.

PR5 made the training-code reporting scripts problem-aware via a ``TC_PROBLEM``
env var (default ``training_code_beams2d``), mirroring the existing
``TC_ALGORITHM`` lever, so photonics figures/tables/stats read + write their own
subtree without touching beams2d's committed outputs. These tests pin the default
(beams2d, unchanged) and the override.
"""

from __future__ import annotations

import importlib

import pytest


@pytest.mark.unit
def test_stats_build_config_respects_tc_problem(monkeypatch):
    """training_code_stats.build_config reads TC_PROBLEM at call time."""
    from benchmarks.evaluations.stats import training_code_stats as tcs

    monkeypatch.delenv("TC_PROBLEM", raising=False)
    assert tcs.build_config("cgan_cnn_2d").problem == "training_code_beams2d"

    monkeypatch.setenv("TC_PROBLEM", "training_code_photonics2d")
    assert tcs.build_config("cgan_cnn_2d").problem == "training_code_photonics2d"


@pytest.mark.unit
def test_gen_tc_table_problem_defaults_and_overrides(monkeypatch):
    """gen_tc_table.PROBLEM (import-time) defaults to beams2d, honors TC_PROBLEM."""
    from benchmarks.evaluations.plots import gen_tc_table as gtt

    try:
        monkeypatch.delenv("TC_PROBLEM", raising=False)
        importlib.reload(gtt)
        assert gtt.PROBLEM == "training_code_beams2d"

        monkeypatch.setenv("TC_PROBLEM", "training_code_photonics2d")
        importlib.reload(gtt)
        assert gtt.PROBLEM == "training_code_photonics2d"
    finally:
        # Restore the module-level default so other importers see beams2d.
        monkeypatch.delenv("TC_PROBLEM", raising=False)
        importlib.reload(gtt)
