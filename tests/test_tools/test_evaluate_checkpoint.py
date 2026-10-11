"""Tests for src/tools/evaluate_checkpoint.py, the CLI the baseline scripts run."""

from __future__ import annotations

import os
from unittest.mock import Mock, patch

import pytest

from src.tools.evaluate_checkpoint import main
from src.tools.mmd_eval import MMD_ONLY_ENV_VAR

_ARGS = [
    "--problem-id",
    "beams2d",
    "--algorithm",
    "cgan_cnn_2d",
    "--seed",
    "3",
    "--wandb-project",
    "engiopt-clean-100",
    "--wandb-entity",
    "someone",
    "--output-csv",
    "out.csv",
]


def _fake_evaluate_model(result: dict) -> Mock:
    tool = Mock()
    tool.invoke.return_value = result
    return tool


@pytest.mark.unit
def test_forwards_arguments_to_evaluate_model(monkeypatch):
    """A baseline goes through the same evaluate_model that grades agent models."""
    monkeypatch.delenv(MMD_ONLY_ENV_VAR, raising=False)
    tool = _fake_evaluate_model({"success": True, "message": "ok"})

    with patch("src.tools.engiopt.evaluate_model", tool):
        assert main(_ARGS) == 0

    tool.invoke.assert_called_once_with(
        {
            "problem_id": "beams2d",
            "algorithm": "cgan_cnn_2d",
            "seed": 3,
            "n_samples": 50,
            "sigma": 10.0,
            "wandb_entity": "someone",
            "wandb_project": "engiopt-clean-100",
            "output_csv": "out.csv",
        }
    )
    assert MMD_ONLY_ENV_VAR not in os.environ


@pytest.mark.unit
def test_mmd_only_sets_the_flag_before_evaluating(monkeypatch):
    monkeypatch.delenv(MMD_ONLY_ENV_VAR, raising=False)
    seen = {}

    def invoke(_):
        seen["flag"] = os.environ.get(MMD_ONLY_ENV_VAR)
        return {"success": True}

    tool = Mock()
    tool.invoke.side_effect = invoke
    with patch("src.tools.engiopt.evaluate_model", tool):
        assert main([*_ARGS, "--mmd-only"]) == 0

    assert seen["flag"] == "1"


@pytest.mark.unit
def test_failure_is_a_nonzero_exit(capsys):
    tool = _fake_evaluate_model({"success": False, "error": "artifact not found"})

    with patch("src.tools.engiopt.evaluate_model", tool):
        assert main(_ARGS) == 1

    assert "artifact not found" in capsys.readouterr().err


@pytest.mark.unit
def test_unsupported_algorithm_is_rejected_before_evaluating():
    tool = _fake_evaluate_model({"success": True})

    with (
        patch("src.tools.engiopt.evaluate_model", tool),
        pytest.raises(SystemExit),
    ):
        main([*_ARGS[:2], "--algorithm", "vqgan", *_ARGS[4:]])

    tool.invoke.assert_not_called()
