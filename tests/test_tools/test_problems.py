"""Tests for the problem registry helpers in ``src.tools.problems``."""

import pytest

from src.tools.problems import (
    DESIGN_PROBLEMS,
    PROBLEM_CLASSES,
    PROBLEM_ID_ENV_VAR,
    SUPPORTED_PROBLEMS,
    harness_problem_id,
)


@pytest.mark.unit
def test_harness_problem_id_passthrough_when_unset(monkeypatch):
    """With no env override, the tool/agent-supplied value is returned unchanged."""
    monkeypatch.delenv(PROBLEM_ID_ENV_VAR, raising=False)
    assert harness_problem_id("beams2d") == "beams2d"
    assert harness_problem_id("photonics2d") == "photonics2d"


@pytest.mark.unit
def test_harness_problem_id_env_override(monkeypatch):
    """The harness env var wins over the supplied value (binds the whole run)."""
    monkeypatch.setenv(PROBLEM_ID_ENV_VAR, "photonics2d")
    assert harness_problem_id("beams2d") == "photonics2d"
    assert harness_problem_id("anything") == "photonics2d"


@pytest.mark.unit
def test_harness_problem_id_empty_env_is_passthrough(monkeypatch):
    """An empty or whitespace-only env value behaves like unset."""
    monkeypatch.setenv(PROBLEM_ID_ENV_VAR, "")
    assert harness_problem_id("beams2d") == "beams2d"
    monkeypatch.setenv(PROBLEM_ID_ENV_VAR, "   \n")
    assert harness_problem_id("beams2d") == "beams2d"


@pytest.mark.unit
def test_harness_problem_id_strips_whitespace(monkeypatch):
    """A valid value with surrounding whitespace (e.g. a shell export) is used."""
    monkeypatch.setenv(PROBLEM_ID_ENV_VAR, "  photonics2d\n")
    assert harness_problem_id("beams2d") == "photonics2d"


@pytest.mark.unit
def test_harness_problem_id_unsupported_falls_back(monkeypatch):
    """An unsupported/typo value is ignored (warn) and the supplied value kept."""
    monkeypatch.setenv(PROBLEM_ID_ENV_VAR, "photonics2")  # typo
    assert harness_problem_id("beams2d") == "beams2d"


@pytest.mark.unit
def test_registered_problems_cover_beams_and_photonics():
    """Both benchmarked problems are registered so injection resolves them."""
    assert "beams2d" in SUPPORTED_PROBLEMS
    assert "photonics2d" in SUPPORTED_PROBLEMS


@pytest.mark.unit
def test_design_problems_cover_the_training_ones_and_all_have_a_class():
    """Every problem the training pipeline takes, the design tools take too."""
    assert set(SUPPORTED_PROBLEMS) <= set(DESIGN_PROBLEMS)
    assert list(PROBLEM_CLASSES) == DESIGN_PROBLEMS


@pytest.mark.unit
def test_thermoelastic_stays_out_of_the_training_pipeline(monkeypatch):
    """It has no training templates or baselines, so the harness must not bind to it."""
    assert "thermoelastic2d" in DESIGN_PROBLEMS
    assert "thermoelastic2d" not in SUPPORTED_PROBLEMS
    monkeypatch.setenv(PROBLEM_ID_ENV_VAR, "thermoelastic2d")
    assert harness_problem_id("beams2d") == "beams2d"
