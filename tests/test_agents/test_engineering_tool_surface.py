"""The engineering agent's surface as the benchmark sees it, pinned.

The benchmark runs the whole supervisor, so the engineering agent's tools,
their schemas and the prompts around them are part of the experiment: one more
tool, or one more line in a prompt, can change what a model does and so the
scores. Tools meant for the chat app alone must therefore leave all of this
byte-identical under ``EVAL_MODE``, which the benchmark harness sets.

The hashes below were taken on main before any such tool existed. If one has to
change on purpose, print the new values with
``python -m tests.test_agents.test_engineering_tool_surface`` and say in the PR
why the benchmark's surface moved.

Every test sets ``EVAL_MODE`` itself: importing ``evaluate_agent`` in-process
(``tests/test_benchmarks/test_evaluate_agent.py``) sets it for the rest of the
session.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest

from src.agents.engineering_agent import EngineeringAgent
from src.agents.supervisor_agent import SupervisorAgent
from src.utils.prompts import SUPERVISOR_CAPABILITIES_PROMPT, strip_suggested_prompts

_TOOLS = [
    "create_problem",
    "simulate_design",
    "optimize_design",
    "render_design",
    "get_problem_details",
    "get_dataset_info",
    "convert_design_to_stl",
    "ask_human_for_clarification",
    "download_wandb_model",
    "list_available_algorithms",
    "load_wandb_model",
    "ml_gan_inference",
    "generate_training_command",
    "evaluate_model",
]

_HASHES = {
    "tool_schemas": "fd54e10f349108a18ea5a765528db0e78113ea61a4062f34ddf7f94090d10a00",
    "engineering_prompt": "fd70142e66024af22bbf22c7def2ce24936d06892073e6fd410be36e402c4c66",
    "routing_prompt": "41133f500d19b41d854cf2defdd30171d8e3de787a016889f60a60a6e5e2f958",
    "routing_prompt_rag_eval": "65da8a8ff482ad2f60a9bde2ef20dd1e0f49de6663ef87d739c72a3260defde0",
    "capabilities_prompt": "7f55e35af63f255736961ccb0c3910f94e68f30560ae64990b656f73075a3919",
}

# What evaluate_agent.py sets: SKIP_MCP and EVAL_MODE for every run, and
# SKIP_ARXIV / SKIP_SEARCH only for rag_beams2d.
_BENCHMARK_ENV = {"EVAL_MODE": "true", "SKIP_MCP": "true"}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _engineering_agent() -> EngineeringAgent:
    with patch("src.agents.base_agent.init_chat_model") as init:
        llm = Mock()
        llm.bind_tools = Mock(return_value=llm)
        init.return_value = llm
        return EngineeringAgent()


def _supervisor(engineering: EngineeringAgent) -> SupervisorAgent:
    """A supervisor whose prompts are built around a real engineering agent."""
    agent_classes = [
        "EngineeringAgent",
        "HPCAgent",
        "SearchAgent",
        "RAGAgent",
        "ArXivAgent",
        "PrusaAgent",
        "ExcalidrawAgent",
        "CLIAgent",
    ]
    patches = [patch(f"src.agents.supervisor_agent.{name}") for name in agent_classes]
    with (
        patch("src.agents.supervisor_agent.init_chat_model", return_value=MagicMock()),
        patch("src.agents.supervisor_agent.get_checkpointer", return_value=None),
    ):
        for p in patches:
            p.start()
        try:
            supervisor = SupervisorAgent()
        finally:
            for p in patches:
                p.stop()
    supervisor.engineering_agent = engineering
    return supervisor


def _tool_schemas(agent: EngineeringAgent) -> str:
    """Each tool's name, description and argument schema, as the model sees them.

    Not ``convert_to_openai_tool``'s JSON, whose layout a langchain-core bump
    can change without any tool changing.
    """
    return json.dumps(
        [
            {"name": t.name, "description": t.description, "args": t.args}
            for t in agent.tools
        ],
        sort_keys=True,
        default=str,
    )


def _surface(monkeypatch: pytest.MonkeyPatch | None = None) -> dict[str, Any]:
    """Everything pinned here, computed under the benchmark's environment."""

    def setenv(name: str, value: str) -> None:
        if monkeypatch is not None:
            monkeypatch.setenv(name, value)
        else:
            import os

            os.environ[name] = value

    for name, value in {
        **_BENCHMARK_ENV,
        "SKIP_ARXIV": "false",
        "SKIP_SEARCH": "false",
    }.items():
        setenv(name, value)
    engineering = _engineering_agent()
    supervisor = _supervisor(engineering)
    surface = {
        "tools": [t.name for t in engineering.tools],
        "tool_schemas": _sha(_tool_schemas(engineering)),
        "engineering_prompt": _sha(
            strip_suggested_prompts(engineering._get_system_prompt())
        ),
        "routing_prompt": _sha(supervisor._build_routing_prompt()),
        "capabilities_prompt": _sha(
            strip_suggested_prompts(
                supervisor._strip_disabled_capabilities(SUPERVISOR_CAPABILITIES_PROMPT)
            )
        ),
    }
    setenv("SKIP_ARXIV", "true")
    setenv("SKIP_SEARCH", "true")
    surface["routing_prompt_rag_eval"] = _sha(supervisor._build_routing_prompt())
    return surface


@pytest.fixture
def surface(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    return _surface(monkeypatch)


@pytest.mark.unit
def test_the_benchmark_sees_the_same_fourteen_tools(surface: dict[str, Any]) -> None:
    assert surface["tools"] == _TOOLS


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(_HASHES))
def test_the_benchmark_sees_the_same_schemas_and_prompts(
    surface: dict[str, Any], name: str
) -> None:
    assert surface[name] == _HASHES[name], (
        f"the benchmark's {name} changed; if on purpose, regenerate with "
        "`python -m tests.test_agents.test_engineering_tool_surface`"
    )


# --- The chat app's surface: the same, plus the chat-only tools ------------------------------


def _chat_app(monkeypatch: pytest.MonkeyPatch, **env: str) -> EngineeringAgent:
    for name, value in {"EVAL_MODE": "false", "SKIP_MCP": "true", **env}.items():
        monkeypatch.setenv(name, value)
    return _engineering_agent()


@pytest.mark.unit
def test_the_chat_app_adds_step_export_after_the_stl_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "src.agents.engineering_agent.step_export_available", lambda: True
    )

    names = [t.name for t in _chat_app(monkeypatch).tools]

    stl = _TOOLS.index("convert_design_to_stl")
    assert names == [*_TOOLS[: stl + 1], "export_design_to_step", *_TOOLS[stl + 1 :]]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("env", "installed"),
    [({"SKIP_CAD_TOOLS": "true"}, True), ({}, False)],
    ids=["switched off", "OCP not installed"],
)
def test_without_the_tool_the_chat_app_sees_the_benchmark_surface(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], installed: bool
) -> None:
    monkeypatch.setattr(
        "src.agents.engineering_agent.step_export_available", lambda: installed
    )
    agent = _chat_app(monkeypatch, **env)
    supervisor = _supervisor(agent)

    assert [t.name for t in agent.tools] == _TOOLS
    assert (
        _sha(strip_suggested_prompts(agent._get_system_prompt()))
        == _HASHES["engineering_prompt"]
    )
    # The chat app does not set SKIP_ARXIV/SKIP_SEARCH, which is the normal run.
    monkeypatch.setenv("SKIP_ARXIV", "false")
    monkeypatch.setenv("SKIP_SEARCH", "false")
    assert _sha(supervisor._build_routing_prompt()) == _HASHES["routing_prompt"]


@pytest.mark.unit
def test_with_the_tool_its_prompt_lines_are_the_only_difference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.utils.prompts import (
        STEP_EXPORT_CAPABILITY_LINE,
        STEP_EXPORT_GUIDELINE,
        STEP_EXPORT_ROUTING_LINE,
        STEP_EXPORT_TOOL_LINE,
    )

    monkeypatch.setattr(
        "src.agents.engineering_agent.step_export_available", lambda: True
    )
    agent = _chat_app(monkeypatch, SKIP_ARXIV="false", SKIP_SEARCH="false")
    supervisor = _supervisor(agent)

    prompt = strip_suggested_prompts(agent._get_system_prompt())
    routing = supervisor._build_routing_prompt()
    capabilities = strip_suggested_prompts(
        supervisor._strip_disabled_capabilities(SUPERVISOR_CAPABILITIES_PROMPT)
    )

    for text, lines, pinned in [
        (prompt, (STEP_EXPORT_TOOL_LINE, STEP_EXPORT_GUIDELINE), "engineering_prompt"),
        (
            routing,
            (STEP_EXPORT_CAPABILITY_LINE, STEP_EXPORT_ROUTING_LINE),
            "routing_prompt",
        ),
        (capabilities, (STEP_EXPORT_CAPABILITY_LINE,), "capabilities_prompt"),
    ]:
        without = text
        for line in lines:
            assert line in text, (pinned, line)
            without = without.replace(line, "")
        assert _sha(without) == _HASHES[pinned], pinned


@pytest.mark.unit
def test_the_benchmark_harness_switches_the_cad_tools_off() -> None:
    """Importing evaluate_agent sets EVAL_MODE, which must turn the tools off.

    In a subprocess, because the import also sets EVAL_MODE in this process.
    """
    import subprocess
    import sys

    probe = (
        "import benchmarks.evaluations.evaluate_agent\n"
        "from config import config\n"
        "print('CAD', config.cad_tools_enabled)"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False
    )
    assert "CAD False" in out.stdout, out.stderr[-2000:]


if __name__ == "__main__":
    print(json.dumps(_surface(), indent=1))
