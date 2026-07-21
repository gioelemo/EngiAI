"""Tests for benchmarks/evaluations/run_full_benchmark.py --algorithm threading.

The orchestrator must append ``--algorithm <val>`` to the child generate_prompts /
evaluate_agent commands ONLY for ``training_code_*`` problems, keeping every other
problem's command (and its Weave trace) byte-identical. These tests mock the
``run_command`` seam and inspect the constructed argv.
"""

from __future__ import annotations

import pytest

import benchmarks.evaluations.run_full_benchmark as rb


@pytest.fixture
def captured(monkeypatch) -> list[list[str]]:
    """Capture every argv ``run_command`` would have executed (returning success)."""
    calls: list[list[str]] = []

    def _capture(cmd, **_kwargs):  # cwd / env absorbed
        calls.append(cmd)
        return 0

    monkeypatch.setattr(rb, "run_command", _capture)
    return calls


def _algo_of(cmd: list[str]) -> str | None:
    return cmd[cmd.index("--algorithm") + 1] if "--algorithm" in cmd else None


@pytest.mark.unit
def test_training_code_threads_algorithm_into_both_children(captured) -> None:
    rb.generate_prompts(
        "training_code_beams2d", 5, 1, "t2-terse", algorithm="diffusion_2d_cond"
    )
    rb.run_agent_evaluation(
        "training_code_beams2d",
        5,
        1,
        "openai:gpt-5-mini",
        "t2-terse",
        "all",
        "no_rag",
        algorithm="diffusion_2d_cond",
    )
    assert [_algo_of(c) for c in captured] == ["diffusion_2d_cond", "diffusion_2d_cond"]


@pytest.mark.unit
def test_non_training_code_omits_algorithm(captured) -> None:
    # Even when an algorithm is passed, a non-training-code problem must not receive
    # --algorithm, so its command stays byte-identical to the pre-flag behaviour.
    rb.generate_prompts("beams2d", 5, 1, "full", algorithm="diffusion_2d_cond")
    rb.run_agent_evaluation(
        "beams2d", 5, 1, "openai:gpt-5-mini", "full", "all", "no_rag"
    )
    assert all("--algorithm" not in c for c in captured)


@pytest.mark.unit
def test_algorithm_defaults_to_cgan(captured) -> None:
    # A training-code caller that omits algorithm falls back to the cGAN default.
    rb.generate_prompts("training_code_beams2d", 5, 1, "t2-terse")
    assert _algo_of(captured[0]) == rb.DEFAULT_ALGORITHM == "cgan_cnn_2d"
