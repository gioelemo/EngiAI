"""Tests for the single-agent baseline (benchmarks/evaluations/single_agent.py).

The baseline must offer exactly the tools the supervisor could have used in the
same run, prompt with each specialist's own instructions, and run through the
harness's trial handling, without overwriting the supervisor's results.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import Any
from unittest.mock import Mock, patch

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from benchmarks.evaluations import evaluate_agent
from benchmarks.evaluations import single_agent as sa
from src.utils.prompts import strip_suggested_prompts

pytestmark = pytest.mark.unit

# What evaluate_agent.py sets for the workflow problems, and on top of it for
# rag_beams2d without MMORE (with it, the retrieval agent has tools too).
WORKFLOW_ENV = {
    "EVAL_MODE": "true",
    "SKIP_MCP": "true",
    "SKIP_MMORE": "true",
    "SKIP_ARXIV": "false",
    "SKIP_SEARCH": "false",
}
RAG_ENV = {**WORKFLOW_ENV, "SKIP_ARXIV": "true", "SKIP_SEARCH": "true"}


class ToolCallingFake(GenericFakeChatModel):
    """A fake chat model that accepts bound tools and answers from a script."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> ToolCallingFake:
        return self


def _mock_llm() -> Mock:
    llm = Mock()
    llm.bind_tools = Mock(return_value=llm)
    return llm


@pytest.fixture
def workflow_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in WORKFLOW_ENV.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def rag_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in RAG_ENV.items():
        monkeypatch.setenv(name, value)


def build(llm: Any = None) -> sa.SingleAgent:
    """A SingleAgent whose model calls are stubbed; the tools are the real ones."""
    llm = llm if llm is not None else _mock_llm()
    with (
        patch("src.agents.base_agent.init_chat_model", return_value=llm),
        patch("src.agents.supervisor_agent.init_chat_model", return_value=_mock_llm()),
    ):
        return sa.SingleAgent(model_name="openai:gpt-5-mini")


@pytest.fixture
def agent(workflow_env: None) -> Iterator[sa.SingleAgent]:  # noqa: ARG001
    yield build()


# ---------------------------------------------------------------- tools offered


def test_offers_the_tools_of_every_specialist_but_the_cli(agent) -> None:
    titles = [title for title, _ in agent.specialists]
    assert titles == ["Engineering design", "HPC cluster", "Web search", "arXiv papers"]

    names = [tool.name for tool in agent.tools]
    expected = {
        tool.name for _, specialist in agent.specialists for tool in specialist.tools
    }
    assert set(names) == expected
    assert len(names) == len(set(names))  # evaluate_model is in two specialists
    assert "optimize_design" in names
    assert "submit_slurm_job" in names
    assert "execute_cli_command" not in names


def test_retrieval_benchmark_drops_search_and_arxiv(rag_env) -> None:  # noqa: ARG001
    titles = [title for title, _ in build().specialists]

    assert titles == ["Engineering design", "HPC cluster"]


def test_tool_less_specialists_are_left_out(agent) -> None:
    # Without MMORE and the printer server those agents have no tools, and the
    # supervisor answers for them itself rather than delegating.
    titles = [title for title, _ in agent.specialists]
    assert "Document retrieval" not in titles
    assert "3D printing" not in titles


# --------------------------------------------------------------------- prompts


def test_prompt_is_each_specialists_own_under_a_header(agent) -> None:
    prompt = agent._get_system_prompt()

    assert prompt.startswith(sa.SINGLE_AGENT_HEADER)
    for title, specialist in agent.specialists:
        own = strip_suggested_prompts(specialist._get_system_prompt()).strip()
        assert f"# {title}\n\n{own}" in prompt
    assert "Suggested Next Prompts" not in prompt


def test_later_sections_survive_the_suggestion_stripping(agent) -> None:
    # The stripping pattern runs to the end of the text, so the last section
    # being present shows each one was stripped on its own.
    title, last = agent.specialists[-1]
    prompt = agent._get_system_prompt()

    assert prompt.rstrip().endswith(
        strip_suggested_prompts(last._get_system_prompt()).strip()
    )
    assert f"# {title}" in prompt


# ----------------------------------------------------------------------- graph


def test_runs_a_tool_and_answers(workflow_env) -> None:  # noqa: ARG001
    fake = ToolCallingFake(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "ask_human_for_clarification",
                            "args": {"clarification_request": "Which volume fraction?"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )
    )
    agent = build(fake)

    result = agent.invoke(
        {"messages": [HumanMessage(content="Design a stiff beam.")]},
        {"configurable": {"thread_id": "single-test"}},
    )

    names = [m.name for m in result["messages"] if m.type == "tool"]
    assert names == ["ask_human_for_clarification"]
    assert isinstance(result["messages"][-1], AIMessage)
    assert agent.graph is agent.agent


# ---------------------------------------------------------------------- harness


def _parse(monkeypatch: pytest.MonkeyPatch, *argv: str) -> Any:
    monkeypatch.setattr(sys, "argv", ["evaluate_agent.py", *argv])
    return evaluate_agent.parse_arguments()


def test_single_needs_its_own_results_root(monkeypatch) -> None:
    monkeypatch.delenv("EVAL_RESULTS_BASE_DIR", raising=False)

    with pytest.raises(SystemExit):
        _parse(monkeypatch, "--problem", "beams2d", "--agent-config", "single")


def test_single_runs_under_the_models_own_name(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("EVAL_RESULTS_BASE_DIR", str(tmp_path))

    args = _parse(
        monkeypatch,
        "--problem",
        "beams2d",
        "--agent-config",
        "single",
        "--model",
        "openai:gpt-5-mini",
    )

    assert evaluate_agent.resolve_model_name(args) == "openai:gpt-5-mini"


def test_single_is_refused_outside_its_problems(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("EVAL_RESULTS_BASE_DIR", str(tmp_path))

    with pytest.raises(SystemExit):
        _parse(
            monkeypatch, "--problem", "hpc_train_beams2d", "--agent-config", "single"
        )


@pytest.mark.parametrize(
    ("agent_config", "built"),
    [("single", "SingleAgent"), ("supervisor", "SupervisorAgent")],
)
def test_predict_builds_the_configured_system(agent_config: str, built: str) -> None:
    final = AIMessage(content="done")
    system = Mock()
    system.invoke.return_value = {"messages": [HumanMessage(content="p"), final]}
    others = {"SingleAgent", "SupervisorAgent"} - {built}

    with (
        patch.object(evaluate_agent, built, return_value=system) as chosen,
        patch.object(evaluate_agent, others.pop()) as other,
    ):
        wrapper = evaluate_agent.EngineeringAgent(
            model_name="openai:gpt-5-mini", agent_config=agent_config
        )
        out = wrapper.predict("p")

    chosen.assert_called_once()
    other.assert_not_called()
    assert out["response"] == "done"
