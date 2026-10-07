"""
Tests for BaseAgent core logic methods.

Covers edge cases and error paths in _tool_node, _should_continue,
and _clarification_response that are not exercised by other test files.
"""

from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from src.tools.hpc import SUBMISSION_BUDGET_EXHAUSTED_MARKER
from tests.test_agents.conftest import make_cli_agent, make_hpc_agent

# --- _tool_node ---


@pytest.mark.unit
def test_tool_node_exception_becomes_tool_message():
    """When a tool raises, _tool_node must return a ToolMessage with the error text.

    OpenAI rejects responses that leave a tool_call_id without a corresponding
    ToolMessage, so errors must always be wrapped.
    """
    agent = make_cli_agent()

    # Register a fake tool that always raises
    @tool
    def boom(x: str) -> str:  # noqa: ARG001
        """A tool that explodes."""
        raise ValueError("kaboom")

    agent.tools = [boom]
    agent.tools_by_name = {"boom": boom}

    state = {
        "messages": [
            HumanMessage(content="do something"),
            AIMessage(
                content="",
                tool_calls=[{"id": "tc1", "name": "boom", "args": {"x": "go"}}],
            ),
        ]
    }
    result = agent._tool_node(state)
    msgs = result["messages"]
    assert len(msgs) == 1
    assert isinstance(msgs[0], ToolMessage)
    assert msgs[0].tool_call_id == "tc1"
    assert "❌ Error executing tool 'boom'" in msgs[0].content
    assert "kaboom" in msgs[0].content


@pytest.mark.unit
def test_tool_node_non_ai_last_message_returns_empty():
    """_tool_node must return empty messages when last message is not an AIMessage."""
    agent = make_cli_agent()
    state = {
        "messages": [
            HumanMessage(content="hello"),
        ]
    }
    result = agent._tool_node(state)
    assert result == {"messages": []}


@pytest.mark.unit
def test_llm_call_repairs_web_fetch_alias_for_search_agents():
    """Local models may call web_fetch despite only web_search being bound."""
    agent = make_cli_agent()

    @tool
    def web_search(query: str) -> str:  # noqa: ARG001
        """Search the web."""
        return "result"

    agent.tools = [web_search]
    agent.tools_by_name = {"web_search": web_search}
    response = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "tc1",
                "name": "web_fetch",
                "args": {
                    "url": "https://example.com/page",
                    "prompt": "find the current value",
                },
            }
        ],
    )
    agent.llm_with_tools = Mock()
    agent.llm_with_tools.invoke.return_value = response

    result = agent._llm_call(
        {"messages": [HumanMessage(content="look this up")], "llm_calls": 0}
    )

    repaired = result["messages"][0].tool_calls[0]
    assert repaired["name"] == "web_search"
    assert repaired["args"] == {
        "query": "find the current value https://example.com/page"
    }


@pytest.mark.unit
def test_ollama_empty_response_retries_without_reasoning():
    """Thinking-only Ollama responses get one direct-answer retry."""
    agent = make_cli_agent()
    agent.model_name = "ollama:qwen-test"
    agent.llm_with_tools = Mock()
    agent.llm_with_tools.invoke.return_value = AIMessage(content="")
    agent.llm.invoke.return_value = AIMessage(content="Connection succeeded.")
    messages = [HumanMessage(content="Test the connection")]

    response = agent._invoke_llm_with_tools(messages)

    assert response.content == "Connection succeeded."
    assert agent.llm_with_tools.invoke.call_count == 1
    assert agent.llm.invoke.call_count == 1
    assert agent.llm.invoke.call_args.kwargs == {"reasoning": False}


@pytest.mark.unit
@pytest.mark.parametrize("structured", [False, True])
def test_ollama_suggestions_only_response_retries_for_actual_answer(structured):
    agent = make_cli_agent()
    agent.model_name = "ollama:qwen-test"
    agent.llm_with_tools = Mock()
    suggestions = "```suggested_prompts\nSearch again\n---\nRead more\n```"
    content = [{"type": "text", "text": suggestions}] if structured else suggestions
    agent.llm_with_tools.invoke.return_value = AIMessage(content=content)
    agent.llm.invoke.return_value = AIMessage(
        content="Here are the two documentation links."
    )
    messages = [
        SystemMessage(
            content="Search carefully.\n## Suggested Next Prompts\nAlways suggest."
        ),
        HumanMessage(content="Find the documentation"),
    ]
    response = agent._invoke_llm_with_tools(messages)
    assert response.content == "Here are the two documentation links."
    retry = agent.llm.invoke.call_args.args[0]
    assert retry[0].content == "Search carefully."
    assert "actual request" in retry[-1].content
    assert "Suggested Next Prompts" in messages[0].content
    assert agent.llm_with_tools.invoke.call_count == 1
    assert agent.llm.invoke.call_count == 1


@pytest.mark.unit
def test_ollama_repeated_empty_answer_stops_with_visible_failure():
    agent = make_cli_agent()
    agent.model_name = "ollama:qwen-test"
    agent.llm_with_tools = Mock()
    agent.llm_with_tools.invoke.return_value = AIMessage(
        content="```suggested_prompts\nTry again\n```"
    )
    agent.llm.invoke.return_value = agent.llm_with_tools.invoke.return_value
    response = agent._invoke_llm_with_tools([HumanMessage(content="Find a paper")])
    assert "No readable answer" in response.content
    assert agent.llm_with_tools.invoke.call_count == 1
    assert agent.llm.invoke.call_count == 1


@pytest.mark.unit
@pytest.mark.parametrize("tool_call", [False, True])
def test_ollama_valid_answer_or_tool_call_is_not_retried(tool_call):
    agent = make_cli_agent()
    agent.model_name = "ollama:qwen-test"
    response = AIMessage(
        content="" if tool_call else "Answer.\n```suggested_prompts\nRead more\n```",
        tool_calls=[{"name": "web_search", "args": {}, "id": "tc1"}]
        if tool_call
        else [],
    )
    agent.llm_with_tools.invoke.return_value = response
    assert agent._invoke_llm_with_tools([HumanMessage(content="Search")]) is response
    assert agent.llm_with_tools.invoke.call_count == 1


# --- _should_continue ---


@pytest.mark.unit
def test_should_continue_hallucination_guard():
    """When agent.tools is empty, tool calls from the LLM must be ignored (→ __end__).

    Some models (e.g. Gemini) hallucinate tool calls even when no tools were bound.
    Routing to tool_node would cause a KeyError and an infinite loop.
    """
    agent = make_cli_agent()
    agent.tools = []  # empty — no tools registered
    agent.tools_by_name = {}

    state = {
        "messages": [
            HumanMessage(content="optimize"),
            AIMessage(
                content="",
                tool_calls=[{"id": "tc1", "name": "ghost_tool", "args": {}}],
            ),
        ]
    }
    assert agent._should_continue(state) == "__end__"


# --- _clarification_response ---


@pytest.mark.unit
def test_clarification_response_extracts_question():
    """Valid clarification ToolMessage → AIMessage containing the question."""
    agent = make_cli_agent()
    state = {
        "messages": [
            HumanMessage(content="optimize a beam"),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "tc1", "name": "ask_human_for_clarification", "args": {}}
                ],
            ),
            ToolMessage(
                content='{"success": true, "question": "What volume fraction?"}',
                tool_call_id="tc1",
                name="ask_human_for_clarification",
            ),
        ]
    }
    result = agent._clarification_response(state)
    msgs = result["messages"]
    assert len(msgs) == 1
    assert isinstance(msgs[0], AIMessage)
    assert msgs[0].content == "What volume fraction?"


@pytest.mark.unit
def test_clarification_response_missing_question_key_returns_empty():
    """JSON payload without a 'question' key must yield no messages."""
    agent = make_cli_agent()
    state = {
        "messages": [
            HumanMessage(content="optimize"),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "tc1", "name": "ask_human_for_clarification", "args": {}}
                ],
            ),
            ToolMessage(
                content='{"success": true}',  # no "question" key
                tool_call_id="tc1",
                name="ask_human_for_clarification",
            ),
        ]
    }
    result = agent._clarification_response(state)
    assert result == {"messages": []}


# --- _should_force_end (budget-driven force-finalize) ---


def _budget_exhausted_tool_message() -> ToolMessage:
    """A ToolMessage like submit_slurm_job returns once the per-trial cap is hit."""
    return ToolMessage(
        content=(
            "{'status': 'failed', 'message': '"
            f"{SUBMISSION_BUDGET_EXHAUSTED_MARKER}: 3/3 full training jobs already "
            "submitted for this task. Do NOT submit again ...'}"
        ),
        tool_call_id="tc_submit",
        name="submit_slurm_job",
    )


@pytest.mark.unit
def test_base_agent_force_end_hook_default_false():
    """The BaseAgent hook is a no-op: a non-HPC agent never force-ends, even with a
    budget marker present -> normal routing to tool_node."""
    agent = make_cli_agent()
    state = {
        "messages": [
            HumanMessage(content="go"),
            _budget_exhausted_tool_message(),
            AIMessage(
                content="",
                tool_calls=[{"id": "t", "name": "run_command", "args": {}}],
            ),
        ]
    }
    assert agent._should_force_end(state) is False
    assert agent._should_continue(state) == "tool_node"


@pytest.mark.unit
def test_hpc_force_end_false_without_budget_marker():
    """No budget-exhausted marker in history -> never force-ends."""
    agent = make_hpc_agent()
    state = {
        "messages": [
            HumanMessage(content="train a model"),
            AIMessage(
                content="",
                tool_calls=[{"id": "t", "name": "write_training_script", "args": {}}],
            ),
        ]
    }
    assert agent._should_force_end(state) is False


@pytest.mark.unit
def test_hpc_force_end_false_within_grace_turns():
    """Budget exhausted but still within the churn grace window (fewer than
    _POST_BUDGET_TURNS churn turns) -> keep going."""
    agent = make_hpc_agent()
    assert agent._POST_BUDGET_TURNS == 3
    state = {
        "messages": [
            HumanMessage(content="train"),
            _budget_exhausted_tool_message(),
            AIMessage(
                content="",
                tool_calls=[{"id": "w1", "name": "write_training_script", "args": {}}],
            ),  # churn turn 1
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "v1", "name": "validate_training_script", "args": {}}
                ],
            ),  # churn turn 2 (< 3)
        ]
    }
    assert agent._should_force_end(state) is False


@pytest.mark.unit
def test_hpc_force_end_true_after_grace_turns():
    """Budget exhausted and the agent kept churning past the grace window -> force
    END, even though it is still emitting tool calls."""
    agent = make_hpc_agent()
    # _POST_BUDGET_TURNS AIMessages after the marker, still trying to churn.
    churn = [
        AIMessage(
            content="",
            tool_calls=[{"id": "w", "name": "write_training_script", "args": {}}],
        )
        for _ in range(agent._POST_BUDGET_TURNS)
    ]
    state = {
        "messages": [
            HumanMessage(content="train"),
            _budget_exhausted_tool_message(),
            *churn,
        ]
    }
    assert agent._should_force_end(state) is True
    # _should_continue honors the hook: the loop stops despite the pending tool
    # call. It routes via force_end (which answers the abandoned call, then
    # ENDs) rather than straight to END, because leaving a tool_call_id without
    # a response makes the NEXT request on this thread invalid.
    assert agent._should_continue(state) == "force_end"


@pytest.mark.unit
def test_hpc_force_end_lets_finalize_call_through_at_boundary():
    """A finalize call (evaluate_model) is always let through, even after the agent
    has already burned its churn budget -- so a completed job still gets scored
    instead of being cut off at the grace boundary."""
    agent = make_hpc_agent()
    churn = [
        AIMessage(
            content="",
            tool_calls=[{"id": f"w{i}", "name": "write_training_script", "args": {}}],
        )
        for i in range(agent._POST_BUDGET_TURNS)  # 3 churn turns already burned
    ]
    state = {
        "messages": [
            HumanMessage(content="train"),
            _budget_exhausted_tool_message(),
            *churn,
            AIMessage(
                content="",
                tool_calls=[{"id": "e", "name": "evaluate_model", "args": {}}],
            ),  # finalize call lands on the boundary turn
        ]
    }
    assert agent._should_force_end(state) is False
    assert agent._should_continue(state) == "tool_node"  # evaluate_model still runs


@pytest.mark.unit
def test_hpc_force_end_finalize_turns_do_not_consume_budget():
    """Finalize turns never count toward the churn window, so a run that only
    finalizes (even repeatedly) is never force-ended."""
    agent = make_hpc_agent()
    finalize = [
        AIMessage(
            content="",
            tool_calls=[{"id": f"e{i}", "name": "evaluate_model", "args": {}}],
        )
        for i in range(agent._POST_BUDGET_TURNS + 2)
    ]
    state = {
        "messages": [
            HumanMessage(content="train"),
            _budget_exhausted_tool_message(),
            *finalize,
        ]
    }
    assert agent._should_force_end(state) is False


@pytest.mark.unit
def test_hpc_force_end_resumes_churn_after_finalize():
    """After a finalize call, renewed churn still counts (the finalize turn itself is
    excluded) and eventually force-ends."""
    agent = make_hpc_agent()
    churn = [
        AIMessage(
            content="",
            tool_calls=[{"id": f"w{i}", "name": "write_training_script", "args": {}}],
        )
        for i in range(agent._POST_BUDGET_TURNS)
    ]
    state = {
        "messages": [
            HumanMessage(content="train"),
            _budget_exhausted_tool_message(),
            AIMessage(
                content="",
                tool_calls=[{"id": "e", "name": "evaluate_model", "args": {}}],
            ),  # finalize (not counted)
            *churn,  # 3 churn turns -> hits the limit, last turn is churn
        ]
    }
    assert agent._should_force_end(state) is True
    # Last turn is churn -- a pending tool call -- so the stop goes via
    # force_end to close it. See test_hpc_force_end_true_after_grace_turns.
    assert agent._should_continue(state) == "force_end"


@pytest.mark.unit
def test_clarification_response_no_matching_tool_message_returns_empty():
    """When no ask_human_for_clarification ToolMessage exists, return empty."""
    agent = make_cli_agent()
    state = {
        "messages": [
            HumanMessage(content="hello"),
            AIMessage(content="hi there"),
        ]
    }
    result = agent._clarification_response(state)
    assert result == {"messages": []}


# --- _force_end_node ---
#
# _should_force_end deliberately preempts a pending tool call (HPCAgent
# inspects the call itself before deciding), which leaves an AIMessage carrying
# tool_calls that nothing answers. OpenAI rejects that history on the NEXT
# request, so the failure surfaces one turn later than its cause.


@pytest.mark.unit
def test_force_end_answers_the_call_it_cut_off():
    agent = make_cli_agent()
    state = {
        "messages": [
            HumanMessage(content="go"),
            AIMessage(
                content="", tool_calls=[{"id": "c1", "name": "run_command", "args": {}}]
            ),
        ]
    }

    result = agent._force_end_node(state)

    assert len(result["messages"]) == 1
    answer = result["messages"][0]
    assert isinstance(answer, ToolMessage)
    assert answer.tool_call_id == "c1"
    assert answer.name == "run_command"
    # The model reads this: it must not imply the tool ran.
    assert "Not executed" in answer.content


@pytest.mark.unit
def test_force_end_answers_every_call_in_a_parallel_batch():
    """One unanswered id out of three is just as invalid as three."""
    agent = make_cli_agent()
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "a", "name": "t1", "args": {}},
                    {"id": "b", "name": "t2", "args": {}},
                    {"id": "c", "name": "t3", "args": {}},
                ],
            )
        ]
    }

    result = agent._force_end_node(state)

    assert {m.tool_call_id for m in result["messages"]} == {"a", "b", "c"}


@pytest.mark.unit
def test_force_end_adds_nothing_when_there_was_no_pending_call():
    """Reachable via a stop on a prose turn -- nothing to close."""
    agent = make_cli_agent()
    state = {"messages": [AIMessage(content="all done")]}

    assert agent._force_end_node(state) == {"messages": []}


@pytest.mark.unit
def test_a_forced_stop_on_a_prose_turn_still_goes_straight_to_end():
    """Only the tool-call case needs the extra node.

    A prose turn counts as churn too, so three of them (the last one prose)
    exhausts the window with nothing pending to close.
    """
    agent = make_hpc_agent()
    state = {
        "messages": [
            HumanMessage(content="train"),
            _budget_exhausted_tool_message(),
            AIMessage(
                content="",
                tool_calls=[{"id": "w1", "name": "write_training_script", "args": {}}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "w2", "name": "write_training_script", "args": {}}],
            ),
            AIMessage(content="I have stopped."),
        ]
    }

    assert agent._should_force_end(state) is True
    assert agent._should_continue(state) == "__end__"


@pytest.mark.unit
def test_force_end_is_wired_into_the_graph():
    """A node unreachable from _should_continue would fail at compile time, but
    a missing edge to END would hang instead."""
    agent = make_cli_agent()

    graph = agent.agent.get_graph()
    assert "force_end" in graph.nodes
    assert any(
        edge.source == "force_end" and edge.target == "__end__" for edge in graph.edges
    )
