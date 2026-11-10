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
from unittest.mock import Mock, patch

import pytest

from src.agents.cad_agent import CADAgent
from src.agents.engineering_agent import EngineeringAgent
from src.agents.supervisor_agent import SupervisorAgent
from src.utils.prompts import SUPERVISOR_CAPABILITIES_PROMPT, strip_suggested_prompts
from tests.test_agents.conftest import patched_agents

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
    "router_schema": "ebc8ac56dbd77cef99db6e0674f803e14ba657b3c7ee43c43c4c9b5ac863198b",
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


def _cad_agent() -> CADAgent:
    with patch("src.agents.base_agent.init_chat_model") as init:
        llm = Mock()
        llm.bind_tools = Mock(return_value=llm)
        init.return_value = llm
        return CADAgent()


def _supervisor(
    engineering: EngineeringAgent, cad: CADAgent | None = None
) -> SupervisorAgent:
    """A supervisor whose prompts are built around a real engineering agent.

    ``cad`` is the CAD agent it builds if the environment lets it build one;
    otherwise every agent but engineering is a MagicMock, which counts as off.
    """
    with patched_agents(**({"CADAgent": cad} if cad is not None else {})):
        supervisor = SupervisorAgent()
    supervisor.engineering_agent = engineering
    return supervisor


def _router_schema(supervisor: SupervisorAgent) -> str:
    """The routing schema, read from the call that handed it to the router model.

    Its title, docstring and every field's description and enum reach the router
    on every turn, so they are as much part of the benchmark as the prompts.
    """
    bound = supervisor.llm.with_structured_output.call_args.args[0]  # type: ignore[attr-defined]
    return json.dumps(bound.model_json_schema(), sort_keys=True)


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
        "router_schema": _sha(_router_schema(supervisor)),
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

_CHAT_ONLY = ["export_design_to_step", "check_design_stiffness"]


def _chat_app(
    monkeypatch: pytest.MonkeyPatch,
    installed: tuple[bool, bool, bool] = (True, True, True),
    **env: str,
) -> EngineeringAgent:
    """An engineering agent as the chat app builds it.

    ``installed`` is (OCP, scikit-fem, build123d): what the STEP export, the
    stiffness check and the CAD agent each need.
    """
    for name, value in {"EVAL_MODE": "false", "SKIP_MCP": "true", **env}.items():
        monkeypatch.setenv(name, value)
    step, check, cad = installed
    monkeypatch.setattr(
        "src.agents.engineering_agent.step_export_available", lambda: step
    )
    monkeypatch.setattr(
        "src.agents.engineering_agent.structural_check_available", lambda: check
    )
    monkeypatch.setattr("src.cad.cad_modeling_available", lambda: cad)
    return _engineering_agent()


def _prompt_lines() -> dict[str, dict[str, tuple[str, ...]]]:
    """Each chat-only tool's lines, by the pinned prompt they are added to."""
    from src.utils import prompts

    return {
        "export_design_to_step": {
            "engineering_prompt": (
                prompts.STEP_EXPORT_TOOL_LINE,
                prompts.STEP_EXPORT_GUIDELINE,
            ),
            "routing_prompt": (
                prompts.STEP_EXPORT_CAPABILITY_LINE,
                prompts.STEP_EXPORT_ROUTING_LINE,
            ),
            "capabilities_prompt": (prompts.STEP_EXPORT_CAPABILITY_LINE,),
        },
        "check_design_stiffness": {
            "engineering_prompt": (
                prompts.STIFFNESS_CHECK_TOOL_LINE,
                prompts.BEAMS2D_LOAD_GUIDELINE,
                prompts.STIFFNESS_CHECK_GUIDELINE,
            ),
            "routing_prompt": (
                prompts.STIFFNESS_CHECK_CAPABILITY_LINE,
                prompts.STIFFNESS_CHECK_ROUTING_LINE,
            ),
            "capabilities_prompt": (prompts.STIFFNESS_CHECK_CAPABILITY_LINE,),
        },
    }


def _prompts(agent: EngineeringAgent, cad: CADAgent | None = None) -> dict[str, str]:
    supervisor = _supervisor(agent, cad)
    return {
        "engineering_prompt": strip_suggested_prompts(agent._get_system_prompt()),
        "routing_prompt": supervisor._build_routing_prompt(),
        "router_schema": _router_schema(supervisor),
        "capabilities_prompt": strip_suggested_prompts(
            supervisor._strip_disabled_capabilities(SUPERVISOR_CAPABILITIES_PROMPT)
        ),
    }


@pytest.mark.unit
def test_the_chat_app_adds_its_tools_after_the_stl_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = [t.name for t in _chat_app(monkeypatch).tools]

    stl = _TOOLS.index("convert_design_to_stl")
    assert names == [*_TOOLS[: stl + 1], *_CHAT_ONLY, *_TOOLS[stl + 1 :]]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("env", "installed"),
    [({"SKIP_CAD_TOOLS": "true"}, (True, True, True)), ({}, (False, False, False))],
    ids=["switched off", "nothing installed"],
)
def test_without_the_tools_the_chat_app_sees_the_benchmark_surface(
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    installed: tuple[bool, bool, bool],
) -> None:
    agent = _chat_app(
        monkeypatch, installed, SKIP_ARXIV="false", SKIP_SEARCH="false", **env
    )

    assert [t.name for t in agent.tools] == _TOOLS
    for name, text in _prompts(agent, _cad_agent()).items():
        assert _sha(text) == _HASHES[name], name


@pytest.mark.unit
@pytest.mark.parametrize(
    "installed",
    [(True, True), (True, False), (False, True)],
    ids=["both", "only STEP", "only the check"],
)
def test_each_tool_adds_its_own_prompt_lines_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch, installed: tuple[bool, bool]
) -> None:
    agent = _chat_app(
        monkeypatch, (*installed, False), SKIP_ARXIV="false", SKIP_SEARCH="false"
    )
    offered = [name for name, on in zip(_CHAT_ONLY, installed, strict=True) if on]
    absent = [name for name in _CHAT_ONLY if name not in offered]
    lines = _prompt_lines()

    for pinned, text in _prompts(agent).items():
        without = text
        for tool_name in offered:
            for line in lines[tool_name].get(pinned, ()):
                assert line in text, (pinned, line)
                without = without.replace(line, "")
        for tool_name in absent:
            for line in lines[tool_name].get(pinned, ()):
                assert line not in text, (pinned, line)
        assert _sha(without) == _HASHES[pinned], pinned


# --- The CAD agent: in the chat app only, and only its own lines and enum value -------------


@pytest.mark.unit
def test_the_benchmark_never_builds_the_cad_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in _BENCHMARK_ENV.items():
        monkeypatch.setenv(name, value)

    with patched_agents() as mocks:
        supervisor = SupervisorAgent()

    assert supervisor.cad_agent is None
    mocks["CADAgent"].assert_not_called()
    assert "cad_agent" not in supervisor._build_routing_prompt()
    assert "cad_agent" not in _router_schema(supervisor)


@pytest.mark.unit
def test_the_chat_app_adds_the_cad_agent_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its two prompt pieces and its enum value; without them, the benchmark's surface."""
    from src.utils import prompts

    agent = _chat_app(
        monkeypatch, (False, False, True), SKIP_ARXIV="false", SKIP_SEARCH="false"
    )
    pieces = {
        "routing_prompt": (
            prompts.CAD_AGENT_CAPABILITY_BLOCK,
            prompts.CAD_AGENT_ROUTING_LINE,
        ),
        "capabilities_prompt": (prompts.CAD_AGENT_CAPABILITY_BLOCK,),
    }

    for pinned, text in _prompts(agent, _cad_agent()).items():
        without = text
        if pinned == "router_schema":
            schema = json.loads(text)
            assert schema["title"] == "RouteDecision"
            schema["properties"]["agent"]["enum"].remove("cad_agent")
            without = json.dumps(schema, sort_keys=True)
        for piece in pieces.get(pinned, ()):
            assert piece in text, (pinned, piece)
            without = without.replace(piece, "")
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
        "from src.cad import cad_agent_enabled\n"
        "print('CAD', config.cad_tools_enabled, cad_agent_enabled())"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False
    )
    assert "CAD False False" in out.stdout, out.stderr[-2000:]


if __name__ == "__main__":
    print(json.dumps(_surface(), indent=1))
