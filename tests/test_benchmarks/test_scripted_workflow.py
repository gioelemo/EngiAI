"""Tests for the scripted workflow baseline (benchmarks/evaluations/scripted_workflow.py).

The baseline must call the expected tools with the prompt's own parameters, choose
the conditional branch from its own simulation, and leave a trace the scorers read
exactly as they read an agent's.
"""

# The fake tools take the real tools' arguments, which they do not use.
# ruff: noqa: ARG001

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from benchmarks.evaluations import evaluate_agent
from benchmarks.evaluations import scripted_workflow as sw
from benchmarks.shared.utils import extract_design_from_tool_messages

pytestmark = pytest.mark.unit

RANDOM = {"mirror_y": True, "scale_xy": 2.0, "scale_z": 10.0, "threshold": 0.4}
CONDITIONAL = {
    "conditional": True,
    "compliance_threshold": 100.0,
    "branch_high": {"threshold": 0.4, "mirror_y": True},
    "branch_low": {"threshold": 0.6, "mirror_y": False},
    "common": {"scale_xy": 2.0, "scale_z": 10.0},
}
PHOTONICS_CONDITIONAL = {
    "conditional": True,
    "objective_field": "total_overlap",
    "objective_threshold": 0.46,
    "branch_high": {"threshold": 0.68, "mirror_y": False},
    "branch_low": {"threshold": 0.36, "mirror_y": True},
    "common": {"scale_xy": 1.9, "scale_z": 11.3},
}
MULTI = {
    "multi_export": True,
    "exports": [
        {"label": "A", **RANDOM},
        {
            "label": "B",
            "mirror_y": False,
            "scale_xy": 1.0,
            "scale_z": 5.0,
            "threshold": 0.6,
        },
    ],
}


# ----------------------------------------------------------------- export plans


@pytest.mark.parametrize(
    "style", ["workflow-random", "workflow-derived-params", "workflow-distractor"]
)
def test_single_exports_use_the_expected_parameters(style: str) -> None:
    assert sw.stl_exports(style, RANDOM, {}) == [RANDOM]


@pytest.mark.parametrize(
    ("simulation", "expected"),
    [
        ({"c": 150.0}, {"threshold": 0.4, "mirror_y": True}),
        ({"c": 50.0}, {"threshold": 0.6, "mirror_y": False}),
        ({"compliance": 150.0}, {"threshold": 0.4, "mirror_y": True}),
    ],
)
def test_conditional_branch_follows_the_own_simulation(
    simulation: dict[str, float], expected: dict[str, Any]
) -> None:
    (export,) = sw.stl_exports("workflow-conditional", CONDITIONAL, simulation)

    assert export == {**expected, "scale_xy": 2.0, "scale_z": 10.0}


def test_photonics_conditional_branches_on_overlap() -> None:
    (export,) = sw.stl_exports(
        "workflow-conditional", PHOTONICS_CONDITIONAL, {"total_overlap": 0.07}
    )

    assert export == {
        "threshold": 0.36,
        "mirror_y": True,
        "scale_xy": 1.9,
        "scale_z": 11.3,
    }


def test_multi_export_makes_both_exports() -> None:
    exports = sw.stl_exports("workflow-multi-export", MULTI, {})

    assert [e["threshold"] for e in exports] == [0.4, 0.6]
    assert all("label" not in e for e in exports)


@pytest.mark.parametrize("style", ["full", "natural"])
def test_styles_without_export_export_nothing(style: str) -> None:
    assert sw.stl_exports(style, {}, {}) == []


def test_missing_objective_is_an_error() -> None:
    with pytest.raises(ValueError, match="reported no compliance"):
        sw.stl_exports("workflow-conditional", CONDITIONAL, {"total_overlap": 1.0})


def test_missing_threshold_is_an_error() -> None:
    expected = {k: v for k, v in CONDITIONAL.items() if k != "compliance_threshold"}

    with pytest.raises(ValueError, match="without a branching threshold"):
        sw.stl_exports("workflow-conditional", expected, {"c": 1.0})


# -------------------------------------------------------------------- the trace


def fake_tools(tmp_path, calls: list[tuple[str, dict[str, Any]]]) -> list[Any]:
    """Stand-ins with the real tools' names that record their arguments."""
    design_path = tmp_path / "beams2d_design_optimized.npy"
    np.save(design_path, np.ones((4, 6)))

    @tool
    def optimize_design(
        problem_type: str, seed: int, volfrac: float, forcedist: float, rmin: float
    ) -> dict:
        """Fake optimize."""
        calls.append(("optimize_design", {"volfrac": volfrac, "seed": seed}))
        return {"success": True, "design_path": str(design_path)}

    @tool
    def simulate_design(
        problem_type: str,
        seed: int,
        design_description: str,
        volfrac: float,
        forcedist: float,
        rmin: float,
    ) -> dict:
        """Fake simulate."""
        calls.append(("simulate_design", {"design_description": design_description}))
        return {"success": True, "c": 150.0}

    @tool
    def render_design(
        problem_type: str,
        seed: int,
        design_description: str,
        volfrac: float,
        forcedist: float,
        rmin: float,
    ) -> dict:
        """Fake render."""
        calls.append(("render_design", {}))
        return {"success": True}

    @tool
    def convert_design_to_stl(
        npy_file_path: str,
        problem_type: str,
        threshold: float,
        scale_xy: float,
        scale_z: float,
        mirror_y: bool,
    ) -> dict:
        """Fake export."""
        calls.append(
            (
                "convert_design_to_stl",
                {"npy_file_path": npy_file_path, "threshold": threshold},
            )
        )
        return {"success": True}

    @tool
    def ask_human_for_clarification(clarification_request: str) -> str:
        """Fake clarification."""
        calls.append(("ask_human_for_clarification", {}))
        return "Clarification requested."

    return [
        optimize_design,
        simulate_design,
        render_design,
        convert_design_to_stl,
        ask_human_for_clarification,
    ]


CONDITIONS = {
    "volfrac": 0.4,
    "forcedist": 0.5,
    "rmin": 2.0,
    "overhang_constraint": False,
}


@pytest.mark.parametrize(
    ("style", "expected", "sequence"),
    [
        ("full", {}, ["optimize_design", "simulate_design", "render_design"]),
        ("natural", {}, ["ask_human_for_clarification"]),
        (
            "workflow-random",
            RANDOM,
            ["optimize_design", "simulate_design", "convert_design_to_stl"],
        ),
        (
            "workflow-multi-export",
            MULTI,
            [
                "optimize_design",
                "simulate_design",
                "convert_design_to_stl",
                "convert_design_to_stl",
            ],
        ),
    ],
)
def test_each_style_runs_its_expected_sequence(
    tmp_path, style: str, expected: dict[str, Any], sequence: list[str]
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    run = sw.ScriptedRun("prompt", fake_tools(tmp_path, calls))

    sw.run_workflow(run, "beams2d", style, CONDITIONS, expected, seed=3)

    assert [name for name, _ in calls] == sequence


def test_the_prompt_parameters_and_the_optimized_design_are_passed_on(tmp_path) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    run = sw.ScriptedRun("prompt", fake_tools(tmp_path, calls))

    sw.run_workflow(
        run, "beams2d", "workflow-conditional", CONDITIONS, CONDITIONAL, seed=3
    )

    args = dict(calls)
    assert args["optimize_design"] == {"volfrac": 0.4, "seed": 3}
    assert args["simulate_design"] == {"design_description": "optimized design"}
    assert args["convert_design_to_stl"]["threshold"] == 0.4  # c = 150 > 100: high
    assert args["convert_design_to_stl"]["npy_file_path"].endswith(".npy")


def test_trace_has_the_agent_message_format(tmp_path) -> None:
    run = sw.ScriptedRun("prompt", fake_tools(tmp_path, []))

    sw.run_workflow(run, "beams2d", "full", CONDITIONS, {}, seed=3)
    run.finish("done")

    kinds = [type(m) for m in run.messages]
    assert kinds == [
        HumanMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
    ]
    for call, result in zip(run.messages[1:-1:2], run.messages[2:-1:2], strict=True):
        assert result.tool_call_id == call.tool_calls[0]["id"]
        assert result.name == call.tool_calls[0]["name"]
    # As BaseAgent._tool_node writes it: str() of the tool's result.
    assert run.messages[2].content.startswith("{'success': True, 'design_path':")


def test_scorer_finds_the_design_in_the_trace(tmp_path) -> None:
    run = sw.ScriptedRun("prompt", fake_tools(tmp_path, []))

    sw.run_workflow(run, "beams2d", "full", CONDITIONS, {}, seed=3)

    design = extract_design_from_tool_messages(run.messages, example_id=0)
    assert design is not None
    assert design.shape == (4, 6)


def test_predict_returns_the_harness_output(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sw, "workflow_tools", lambda: fake_tools(tmp_path, []))
    model = sw.ScriptedWorkflowModel(problem_type="beams2d")

    out = model.predict(
        "prompt",
        conditions=repr(CONDITIONS),
        metadata={
            "prompt_style": "workflow-random",
            "seed": 2,
            "stl_expected_params": RANDOM,
        },
    )

    assert out["model"] == sw.SCRIPTED_MODEL_NAME
    assert [c["name"] for c in out["tool_calls_info"]] == [
        "optimize_design",
        "simulate_design",
        "convert_design_to_stl",
    ]
    assert out["response"].startswith("Optimized and simulated")


# ---------------------------------------------------------------------- harness


def test_scripted_runs_are_recorded_under_their_own_name(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_agent.py", "--problem", "beams2d", "--agent-config", "scripted"],
    )

    args = evaluate_agent.parse_arguments()

    assert evaluate_agent.resolve_model_name(args) == "scripted:workflow"


def test_scripted_is_refused_outside_the_workflow_problems(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_agent.py", "--problem", "rag_beams2d", "--agent-config", "scripted"],
    )

    with pytest.raises(SystemExit):
        evaluate_agent.parse_arguments()


def test_supervisor_is_still_the_default(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_agent.py", "--problem", "beams2d", "--model", "openai:gpt-5-mini"],
    )

    args = evaluate_agent.parse_arguments()

    assert args.agent_config == "supervisor"
    assert evaluate_agent.resolve_model_name(args) == "openai:gpt-5-mini"
