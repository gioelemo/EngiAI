"""A scripted baseline for the workflow benchmark: no LLM, the expected tools in order.

For each workflow prompt it calls the same tools an agent would, in the expected
sequence, with the exact parameters stored with the prompt: the design conditions,
and the STL export parameters the scorer validates. In the conditional style it
picks the branch from the objective its own ``simulate_design`` call returned, as
the prompt instructs. In the natural style it asks for clarification, which is the
correct behaviour for an underspecified request.

It records its trace exactly as an agent does -- an ``AIMessage`` carrying each tool
call and a ``ToolMessage`` holding ``str()`` of the tool's result, as
``BaseAgent._tool_node`` writes it -- so the scorers, ``extract_data.py`` and the
rescoring read it unchanged. Its scores are what an error-free execution receives,
which puts the agents' scores in context and checks the scorer: every trial should
complete.

Run it through the evaluation harness with ``--agent-config scripted``. Results land
under ``scripted_workflow/``.
"""

from __future__ import annotations

import ast
import uuid
from typing import Any

import weave
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

SCRIPTED_MODEL_NAME = "scripted:workflow"
SCRIPTED_PROBLEMS = ("beams2d", "photonics2d")

# The design conditions each problem's prompts specify, as optimize_design takes them.
CONDITION_KEYS: dict[str, tuple[str, ...]] = {
    "beams2d": ("volfrac", "forcedist", "rmin"),
    "photonics2d": ("lambda1", "lambda2", "blur_radius"),
}
# Where simulate_design reports each objective a conditional prompt can branch on.
OBJECTIVE_KEYS: dict[str, tuple[str, ...]] = {
    "compliance": ("compliance", "c"),
    "total_overlap": ("total_overlap",),
}
STL_PARAMS = ("threshold", "scale_xy", "scale_z", "mirror_y")
CLARIFICATION = (
    "The request does not give numerical values for the design parameters. "
    "Which volume fraction, load position and filter radius should I use?"
)


def _as_dict(value: Any) -> dict[str, Any]:
    """Prompt fields arrive as dicts, Weave dicts, or their Python repr."""
    if value is None:
        return {}
    if isinstance(value, str):
        parsed = ast.literal_eval(value) if value else {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return dict(value)


def _stl_args(params: dict[str, Any]) -> dict[str, Any]:
    missing = [k for k in STL_PARAMS if k not in params]
    if missing:
        msg = f"expected STL parameters lack {missing}: {params}"
        raise ValueError(msg)
    return {k: params[k] for k in STL_PARAMS}


def objective_value(simulation: dict[str, Any], field: str) -> float:
    """The objective ``field`` as ``simulate_design`` reported it."""
    for key in OBJECTIVE_KEYS.get(field, (field,)):
        if simulation.get(key) is not None:
            return float(simulation[key])
    msg = f"simulate_design reported no {field}: {sorted(simulation)}"
    raise ValueError(msg)


def stl_exports(
    style: str, expected: dict[str, Any], simulation: dict[str, Any]
) -> list[dict[str, Any]]:
    """The STL exports a prompt asks for, with the parameters the scorer validates."""
    if expected.get("multi_export"):
        return [_stl_args(export) for export in expected["exports"]]
    if expected.get("conditional"):
        field = expected.get("objective_field", "compliance")
        threshold = expected.get(
            "objective_threshold", expected.get("compliance_threshold")
        )
        if threshold is None:
            msg = f"conditional prompt without a branching threshold: {expected}"
            raise ValueError(msg)
        branch = (
            "branch_high"
            if objective_value(simulation, field) > float(threshold)
            else "branch_low"
        )
        return [_stl_args({**expected[branch], **expected["common"]})]
    if style.startswith("workflow-"):
        return [_stl_args(expected)]
    return []


class ScriptedRun:
    """Calls tools and records the trace in the form an agent's run produces."""

    def __init__(self, prompt: str, tools: list[Any]) -> None:
        self.messages: list[Any] = [HumanMessage(content=prompt)]
        self._tools = {tool.name: tool for tool in tools}

    def call(self, name: str, args: dict[str, Any]) -> Any:
        """Invoke one tool as ``BaseAgent._tool_node`` does and return its result."""
        call_id = f"call_{uuid.uuid4().hex[:24]}"
        self.messages.append(
            AIMessage(
                content="",
                tool_calls=[
                    {"name": name, "args": args, "id": call_id, "type": "tool_call"}
                ],
            )
        )
        observation = self._tools[name].invoke(args)
        self.messages.append(
            ToolMessage(content=str(observation), tool_call_id=call_id, name=name)
        )
        return observation

    def finish(self, text: str) -> None:
        """Close the trace with the final answer."""
        self.messages.append(AIMessage(content=text))


def run_workflow(  # noqa: PLR0913 - the prompt's fields, as the dataset row holds them
    run: ScriptedRun,
    problem: str,
    style: str,
    conditions: dict[str, Any],
    expected: dict[str, Any],
    seed: int,
) -> str:
    """Execute one prompt's expected workflow; return the final answer's text."""
    if style == "natural":
        run.call(
            "ask_human_for_clarification", {"clarification_request": CLARIFICATION}
        )
        return "I need the design parameters before I can optimize the design."

    design = {"problem_type": problem, "seed": seed}
    design.update({k: conditions[k] for k in CONDITION_KEYS[problem]})
    optimized = run.call("optimize_design", design)
    simulation = run.call(
        "simulate_design", {**design, "design_description": "optimized design"}
    )
    if style == "full":
        run.call("render_design", {**design, "design_description": "optimized design"})
        return "Optimized, simulated and rendered the design."

    for export in stl_exports(style, expected, simulation):
        run.call(
            "convert_design_to_stl",
            {
                "npy_file_path": optimized["design_path"],
                "problem_type": problem,
                **export,
            },
        )
    return "Optimized and simulated the design and exported the requested STL files."


def workflow_tools() -> list[Any]:
    """The tools the workflow benchmark's expected sequences use."""
    from src.tools.engibench import (  # noqa: PLC0415 - heavy imports
        optimize_design,
        render_design,
        simulate_design,
    )
    from src.tools.human_input import ask_human_for_clarification  # noqa: PLC0415
    from src.tools.stl_export import convert_design_to_stl  # noqa: PLC0415

    return [
        optimize_design,
        simulate_design,
        render_design,
        convert_design_to_stl,
        ask_human_for_clarification,
    ]


class ScriptedWorkflowModel(weave.Model):
    """The scripted baseline as a Weave model, scored like any agent."""

    model_name: str = SCRIPTED_MODEL_NAME
    problem_type: str = "beams2d"

    @weave.op()
    def predict(
        self, prompt: str, conditions: Any = None, metadata: Any = None
    ) -> dict[str, Any]:
        """Run one prompt's expected workflow with its stored parameters."""
        from benchmarks.evaluations.evaluate_agent import (  # noqa: PLC0415 - cycle
            build_predict_output,
        )
        from src.tools.engibench import (  # noqa: PLC0415 - heavy imports
            clear_session_state,
            set_session_id,
        )

        meta = _as_dict(metadata)
        thread_id = f"eval_{uuid.uuid4().hex[:8]}"
        set_session_id(thread_id)
        try:
            run = ScriptedRun(prompt, workflow_tools())
            answer = run_workflow(
                run,
                self.problem_type,
                str(meta.get("prompt_style", "full")),
                _as_dict(conditions),
                _as_dict(meta.get("stl_expected_params")),
                int(meta.get("seed") or 0),
            )
            run.finish(answer)
            return build_predict_output(
                run.messages,
                model_name=self.model_name,
                temperature=0.0,
                llm_seed=None,
            )
        finally:
            clear_session_state(thread_id)
