"""The reply guard, UI parser, and smoke checks must agree about visible output."""

from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool

from scripts.smoke_model_profiles import _text_or_calls
from src.ui.message_processing import _process_ai_response, extract_suggested_prompts
from src.utils.response_recovery import is_answer_failure, recover_local_response
from src.utils.response_text import response_text, visible_response_text
from tests.test_agents.conftest import make_cli_agent

pytestmark = pytest.mark.unit

INVISIBLE = [
    "",
    "  ",
    "```suggested_prompts\nSearch again\n---\nRead more\n```",
    "suggested_prompts\nSearch again\nRead more\n",
    "suggested_prompts Search again\nRead more",
    " ```suggested_promptsX\nSearch again\n``` ",
    [{"type": "text", "text": "suggested_prompts\nSearch again\nRead more\n"}],
    [{"type": "reasoning", "reasoning": "Hidden chain of thought"}],
    [],
]


@pytest.mark.parametrize("content", INVISIBLE)
def test_parser_parity_and_answer_only_recovery(content):
    assert not extract_suggested_prompts(response_text(content))[0].strip()
    assert not visible_response_text(content)
    model = Mock()
    model.invoke.return_value = AIMessage(content="Actual answer.")
    messages = [
        SystemMessage(
            content="Be helpful.\n## Suggested Next Prompts\nALWAYS suggest."
        ),
        HumanMessage(content="Find a paper"),
    ]
    reply = recover_local_response(
        AIMessage(content=content),
        messages,
        model_name="ollama:test",
        answer_model=model,
        allow_tools=True,
    )
    assert reply.content == "Actual answer."
    model.invoke.assert_called_once()
    retry = model.invoke.call_args.args[0]
    assert retry[0].content == "Be helpful."
    assert "do not call tools" in retry[-1].content
    assert "ALWAYS suggest" in messages[0].content


@pytest.mark.parametrize("tool_name", ["execute_command", "submit_slurm_job"])
def test_retry_cannot_repeat_an_executed_tool(tool_name):
    agent = make_cli_agent()
    agent.model_name = "ollama:test"
    agent.llm_with_tools = Mock()
    action = Mock(return_value="Command: test\nExit Code: 0\nOutput: complete")

    @tool(tool_name)
    def execute() -> str:
        """Perform the test action."""
        return action()

    agent.tools = [execute]
    agent.tools_by_name = {tool_name: execute}
    call = {"id": "action-1", "name": tool_name, "args": {}}
    state = {
        "messages": [
            HumanMessage(content="Execute once"),
            AIMessage(content="", tool_calls=[call]),
        ]
    }
    state["messages"].extend(agent._tool_node(state)["messages"])
    agent.llm_with_tools.invoke.return_value = AIMessage(
        content="suggested_prompts\nTry again\nRead more\n"
    )
    agent.llm.invoke.return_value = AIMessage(
        content="I will run it again", tool_calls=[{**call, "id": "action-2"}]
    )
    state["messages"].extend(agent._llm_call(state)["messages"])
    reply = state["messages"][-1]
    assert is_answer_failure(reply)
    assert not reply.tool_calls
    assert not reply.invalid_tool_calls
    assert agent._should_continue(state) == "__end__"
    action.assert_called_once()


@pytest.mark.parametrize(
    "retry",
    [
        AIMessage(content=""),
        AIMessage(content="suggested_prompts\nTry again\nRead more\n"),
        AIMessage(
            content="", additional_kwargs={"function_call": {"name": "execute_command"}}
        ),
        AIMessage(
            content="",
            invalid_tool_calls=[
                {"name": "execute_command", "args": "bad", "id": "bad", "error": "bad"}
            ],
        ),
        RuntimeError("unavailable"),
    ],
)
def test_failed_recovery_preserves_cli_output_and_fails_smoke(retry):
    model = Mock()
    if isinstance(retry, Exception):
        model.invoke.side_effect = retry
    else:
        model.invoke.return_value = retry
    reply = recover_local_response(
        AIMessage(content=""),
        [HumanMessage(content="Run once")],
        model_name="ollama:test",
        answer_model=model,
        allow_tools=True,
    )
    output = "Command: echo VERIFIED\nExit Code: 0\nOutput: VERIFIED"
    parts, _ = _process_ai_response(reply, [output])
    assert is_answer_failure(reply)
    assert "VERIFIED" in "\n".join(parts)
    assert visible_response_text(reply.content)
    assert not _text_or_calls(reply, {"execute_command"})
    model.invoke.assert_called_once()


def test_no_tools_bound_hallucination_recovers_instead_of_ending_blank():
    agent = make_cli_agent()
    agent.model_name = "ollama:test"
    agent.llm_with_tools = Mock()
    agent.tools = []
    agent.tools_by_name = {}
    agent.llm_with_tools.invoke.return_value = AIMessage(
        content="", tool_calls=[{"id": "1", "name": "ghost", "args": {}}]
    )
    agent.llm.invoke.return_value = AIMessage(content="No tool is available.")
    reply = agent._llm_call(
        {"messages": [HumanMessage(content="Help")], "llm_calls": 0}
    )["messages"][0]
    assert reply.content == "No tool is available."
    assert not reply.tool_calls


@pytest.mark.parametrize("content", INVISIBLE)
def test_smoke_rejects_hidden_or_suggestions_only_output(content):
    assert not _text_or_calls(AIMessage(content=content), {"web_search"})


def test_cloud_provider_keeps_existing_behavior():
    model = Mock()
    reply = AIMessage(content="")
    assert (
        recover_local_response(
            reply, [], model_name="openai:test", answer_model=model, allow_tools=True
        )
        is reply
    )
    model.invoke.assert_not_called()


def test_smoke_rejects_unknown_calls_even_with_prose():
    reply = AIMessage(
        content="I will search", tool_calls=[{"id": "1", "name": "ghost", "args": {}}]
    )
    assert not _text_or_calls(reply, {"web_search"})
