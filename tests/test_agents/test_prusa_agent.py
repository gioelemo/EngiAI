"""
Tests for prusa_agent module.

These tests cover the PrusaAgent class for 3D printer management.
Most tests use skip_mcp=True to avoid MCP server connection.

PrusaAgent is a ``BaseAgent`` subclass, so the graph contract is BaseAgent's:
nodes ``llm_call`` / ``tool_node`` / ``clarification_response``, and
``_should_continue`` returning ``"tool_node"`` or ``"__end__"``. It used to
reimplement all of that with its own node names and its own literals; the tests
below moved with it.

Patch ``src.agents.base_agent.init_chat_model``, not
``src.agents.prusa_agent.init_chat_model`` -- the latter no longer exists and
patching it raises AttributeError (see CLAUDE.md).
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agents.prusa_agent import PrusaAgent

# ============================================================================
# INITIALIZATION TESTS
# ============================================================================


@pytest.mark.unit
def test_prusa_agent_initialization_skip_mcp():
    """Test PrusaAgent initialization with MCP skipped."""
    agent = PrusaAgent(skip_mcp=True)

    assert agent.tools == []
    assert agent.tools_by_name == {}
    assert agent.mcp_client is None
    assert agent.agent is not None


@pytest.mark.unit
def test_prusa_agent_default_model():
    """Test PrusaAgent uses default model from config."""
    with patch("src.agents.base_agent.config") as mock_config:
        mock_config.llm_model = "gpt-4"
        mock_config.llm_temperature = 0.7
        mock_config.llm_seed = None

        with patch("src.agents.base_agent.init_chat_model") as mock_init:
            mock_init.return_value = MagicMock()
            agent = PrusaAgent(skip_mcp=True)

            assert agent.model_name == "gpt-4"
            assert agent.temperature == 0.7


@pytest.mark.unit
def test_prusa_agent_custom_model():
    """Test PrusaAgent with custom model parameters."""
    with patch("src.agents.base_agent.init_chat_model") as mock_init:
        mock_init.return_value = MagicMock()
        agent = PrusaAgent(
            model_name="gpt-5-mini",
            temperature=0.5,
            skip_mcp=True,
        )

        assert agent.model_name == "gpt-5-mini"
        assert agent.temperature == 0.5


@pytest.mark.unit
def test_prusa_agent_env_skip_mcp(monkeypatch):
    """Test that SKIP_MCP environment variable works."""
    monkeypatch.setenv("SKIP_MCP", "true")

    with patch("src.agents.base_agent.init_chat_model") as mock_init:
        mock_init.return_value = MagicMock()
        agent = PrusaAgent()  # Not passing skip_mcp, should read from env

        assert agent.mcp_client is None


@pytest.mark.unit
def test_the_agent_is_a_base_agent():
    """The whole point of the refactor.

    Everything below inherits rather than being reimplemented, so a guard added
    to BaseAgent reaches this agent without being copied here by hand.
    """
    from src.agents.base_agent import BaseAgent

    agent = PrusaAgent(skip_mcp=True)

    assert isinstance(agent, BaseAgent)
    for inherited in ("_llm_call", "_tool_node", "_should_continue", "_build_agent"):
        assert inherited not in vars(PrusaAgent), (
            f"{inherited} is overridden again -- it should come from BaseAgent"
        )


# ============================================================================
# LLM CALL TESTS
# ============================================================================


@pytest.mark.unit
def test_llm_call_basic():
    """Test basic LLM call."""
    with patch("src.agents.base_agent.init_chat_model") as mock_init:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="Response")
        mock_init.return_value = mock_llm

        agent = PrusaAgent(skip_mcp=True)
        agent.llm_with_tools = mock_llm

        state = {"messages": [HumanMessage(content="Hello")], "llm_calls": 0}
        result = agent._llm_call(state)

        assert "messages" in result
        assert result["llm_calls"] == 1


@pytest.mark.unit
def test_llm_call_counter_is_monotonic():
    """BaseAgent's counter only ever increments.

    The old implementation reset it to 0 whenever the last message was human.
    That reset was already dead: the supervisor delegates with a fresh state
    dict carrying no ``llm_calls`` key at all, so every delegation starts from
    zero regardless.
    """
    with patch("src.agents.base_agent.init_chat_model") as mock_init:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="Response")
        mock_init.return_value = mock_llm

        agent = PrusaAgent(skip_mcp=True)
        agent.llm_with_tools = mock_llm

        state = {"messages": [HumanMessage(content="New message")], "llm_calls": 10}
        result = agent._llm_call(state)

        assert result["llm_calls"] == 11


@pytest.mark.unit
def test_llm_call_max_iterations():
    """Test LLM call keeps counting past any notional budget."""
    with patch("src.agents.base_agent.init_chat_model") as mock_init:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="Response")
        mock_init.return_value = mock_llm

        agent = PrusaAgent(skip_mcp=True)
        agent.llm_with_tools = mock_llm

        state = {
            "messages": [AIMessage(content="Previous response")],
            "llm_calls": 100,
        }
        result = agent._llm_call(state)

        assert result["llm_calls"] == 101


@pytest.mark.unit
def test_llm_call_sends_the_prusa_system_prompt():
    """The agent-specific half of an otherwise inherited node."""
    from src.utils.prompts import PRUSA_AGENT_SYSTEM_PROMPT

    with patch("src.agents.base_agent.init_chat_model") as mock_init:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="Response")
        mock_init.return_value = mock_llm

        agent = PrusaAgent(skip_mcp=True)
        agent.llm_with_tools = mock_llm

        agent._llm_call({"messages": [HumanMessage(content="Hello")], "llm_calls": 0})

    sent = mock_llm.invoke.call_args[0][0]
    assert isinstance(sent[0], SystemMessage)
    # Eval mode strips the suggested-prompts tail, so compare the head.
    assert sent[0].content[:200] == PRUSA_AGENT_SYSTEM_PROMPT[:200]


@pytest.mark.unit
def test_get_system_prompt_returns_the_prusa_prompt():
    from src.utils.prompts import PRUSA_AGENT_SYSTEM_PROMPT

    agent = PrusaAgent(skip_mcp=True)

    assert agent._get_system_prompt() is PRUSA_AGENT_SYSTEM_PROMPT


# ============================================================================
# TOOL NODE TESTS
# ============================================================================


@pytest.mark.unit
def test_tool_node_no_ai_message():
    """Test tool node with non-AI message returns empty."""
    agent = PrusaAgent(skip_mcp=True)

    state = {"messages": [HumanMessage(content="Hello")]}
    result = agent._tool_node(state)

    assert result["messages"] == []


@pytest.mark.unit
def test_tool_node_tool_not_found():
    """An unknown tool still gets a ToolMessage back.

    The wording is BaseAgent's now ("Error executing tool ...", from the
    KeyError) rather than the old bespoke "Tool not found". What matters is
    unchanged and is what this asserts: every tool_call_id gets a response, or
    OpenAI rejects the next request.
    """
    agent = PrusaAgent(skip_mcp=True)

    ai_msg = AIMessage(
        content="Let me check that",
        tool_calls=[{"name": "unknown_tool", "args": {}, "id": "1"}],
    )
    state = {"messages": [ai_msg]}
    result = agent._tool_node(state)

    assert len(result["messages"]) == 1
    assert result["messages"][0].tool_call_id == "1"
    assert "unknown_tool" in result["messages"][0].content
    assert "Error" in result["messages"][0].content


@pytest.mark.unit
def test_tool_node_tool_execution():
    """Test tool node executes tool correctly."""
    agent = PrusaAgent(skip_mcp=True)

    # Add a mock tool
    mock_tool = MagicMock()
    mock_tool.invoke.return_value = "Tool result"
    agent.tools_by_name = {"test_tool": mock_tool}

    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "test_tool", "args": {"arg1": "value"}, "id": "1"}],
    )
    state = {"messages": [ai_msg]}
    result = agent._tool_node(state)

    assert len(result["messages"]) == 1
    assert result["messages"][0].content == "Tool result"
    mock_tool.invoke.assert_called_once_with({"arg1": "value"})


@pytest.mark.unit
def test_tool_node_tool_error():
    """Test tool node handles tool execution errors."""
    agent = PrusaAgent(skip_mcp=True)

    # Add a mock tool that raises an error
    mock_tool = MagicMock()
    mock_tool.invoke.side_effect = Exception("Tool error")
    agent.tools_by_name = {"test_tool": mock_tool}

    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "test_tool", "args": {}, "id": "1"}],
    )
    state = {"messages": [ai_msg]}
    result = agent._tool_node(state)

    assert len(result["messages"]) == 1
    assert "Error" in result["messages"][0].content


@pytest.mark.unit
def test_tool_node_preserves_tool_call_id():
    """Test that tool node preserves tool call IDs."""
    agent = PrusaAgent(skip_mcp=True)

    mock_tool = MagicMock()
    mock_tool.invoke.return_value = "Result"
    agent.tools_by_name = {"test_tool": mock_tool}

    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "test_tool", "args": {}, "id": "call_123"}],
    )
    state = {"messages": [ai_msg]}
    result = agent._tool_node(state)

    # Result should have tool message with matching ID
    assert len(result["messages"]) == 1
    assert result["messages"][0].tool_call_id == "call_123"


@pytest.mark.unit
def test_tool_execution_with_empty_args():
    """Test tool execution with no arguments."""
    agent = PrusaAgent(skip_mcp=True)

    mock_tool = MagicMock()
    mock_tool.invoke.return_value = "Success"
    agent.tools_by_name = {"no_arg_tool": mock_tool}

    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "no_arg_tool", "args": {}, "id": "1"}],
    )
    state = {"messages": [ai_msg]}
    result = agent._tool_node(state)

    assert len(result["messages"]) == 1
    assert result["messages"][0].content == "Success"
    mock_tool.invoke.assert_called_once_with({})


@pytest.mark.unit
def test_tool_node_json_serialization():
    """Test tool node handles JSON serialization properly."""
    agent = PrusaAgent(skip_mcp=True)

    mock_tool = MagicMock()
    mock_tool.invoke.return_value = {"result": "data", "count": 42}
    agent.tools_by_name = {"json_tool": mock_tool}

    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "json_tool", "args": {"key": "value"}, "id": "1"}],
    )
    state = {"messages": [ai_msg]}
    result = agent._tool_node(state)

    # Should convert dict result to string
    assert len(result["messages"]) == 1
    assert isinstance(result["messages"][0].content, str)


@pytest.mark.unit
def test_multiple_tool_calls():
    """Test handling multiple tool calls in one message."""
    agent = PrusaAgent(skip_mcp=True)

    # Add mock tools
    mock_tool1 = MagicMock()
    mock_tool1.invoke.return_value = "Result 1"
    mock_tool2 = MagicMock()
    mock_tool2.invoke.return_value = "Result 2"
    agent.tools_by_name = {"tool1": mock_tool1, "tool2": mock_tool2}

    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {"name": "tool1", "args": {}, "id": "1"},
            {"name": "tool2", "args": {}, "id": "2"},
        ],
    )
    state = {"messages": [ai_msg]}
    result = agent._tool_node(state)

    assert len(result["messages"]) == 2
    assert result["messages"][0].content == "Result 1"
    assert result["messages"][1].content == "Result 2"


# ============================================================================
# SHOULD CONTINUE TESTS
# ============================================================================


@pytest.mark.unit
def test_should_continue_with_tool_calls():
    """Routes to BaseAgent's tool node when a tool call is pending.

    The agent is given a tool: with none bound, a tool call can only be a
    hallucination and _should_continue ends the turn instead.
    """
    agent = PrusaAgent(skip_mcp=True)
    agent.tools = [MagicMock()]

    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "tool", "args": {}, "id": "1"}],
    )
    state = {"messages": [ai_msg], "llm_calls": 1}

    assert agent._should_continue(state) == "tool_node"


@pytest.mark.unit
def test_should_continue_end_no_tool_calls():
    """Test should_continue ends the turn when no tool calls."""
    agent = PrusaAgent(skip_mcp=True)

    ai_msg = AIMessage(content="Here's the answer")
    state = {"messages": [ai_msg], "llm_calls": 1}

    assert agent._should_continue(state) == "__end__"


@pytest.mark.unit
def test_empty_tool_calls():
    """Test AI message with empty tool_calls list."""
    agent = PrusaAgent(skip_mcp=True)

    ai_msg = AIMessage(content="Just a response", tool_calls=[])
    state = {"messages": [ai_msg], "llm_calls": 1}

    assert agent._should_continue(state) == "__end__"


@pytest.mark.unit
def test_a_pending_tool_call_outranks_any_call_count():
    """What the old 20-call budget could never override.

    The budget was checked only AFTER the pending-tool-call branch, so it could
    not break a tool-calling loop -- which is the only thing a budget is for.
    Dropping it changes nothing here, and this pins that down.
    """
    agent = PrusaAgent(skip_mcp=True)
    agent.tools = [MagicMock()]

    ai_msg = AIMessage(
        content="Response",
        tool_calls=[{"name": "test", "args": {}, "id": "1"}],
    )
    state = {"messages": [ai_msg], "llm_calls": 50}

    assert agent._should_continue(state) == "tool_node"


@pytest.mark.unit
def test_a_long_turn_ends_with_the_real_answer():
    """The old summarize node fired here and appended boilerplate after it.

    _should_continue reached its budget check only once the model answered in
    prose -- i.e. exactly when the turn was already finished -- and then spent
    another LLM call to append "the conversation reached the maximum number of
    iterations" as the final message. The supervisor forwards every new message,
    so that boilerplate followed the answer into the transcript.
    """
    agent = PrusaAgent(skip_mcp=True)

    ai_msg = AIMessage(content="Printer MK4 is idle. 42% filament remaining.")
    state = {"messages": [ai_msg], "llm_calls": 25}

    assert agent._should_continue(state) == "__end__"


# ============================================================================
# MCP CLIENT TESTS
# ============================================================================


# The _call_mcp_tool_sync shim is gone with the rest of the bespoke agent: it
# had no caller in src/ -- the tool loader invokes
# src.tools.mcp_tools.call_mcp_tool_sync directly -- and the two tests it had
# here duplicated tests/test_tools/test_mcp_tools.py one layer of indirection
# apart. ExcalidrawAgent, built to the same shape, never had one.


@pytest.mark.unit
def test_an_unreachable_server_leaves_the_agent_toolless_not_broken(monkeypatch):
    """Constructing must not raise when the printer server is absent.

    SupervisorAgent builds every agent inside its own __init__, so an exception
    here surfaces as "the assistant failed to start" -- with a printer stack
    trace, whatever the user was actually doing.

    This became reachable in ordinary use once SKIP_MCP turned into a master
    switch over the whiteboard too: enabling the canvas enables this agent, so
    running the canvas server without the printer server crashed startup.
    """
    monkeypatch.setenv("SKIP_MCP", "false")

    with patch(
        "src.agents.prusa_agent.load_mcp_tools",
        side_effect=ConnectionRefusedError("nothing listening"),
    ):
        agent = PrusaAgent()

    assert agent.tools == []
    assert agent.tools_by_name == {}


@pytest.mark.unit
def test_a_reachable_server_still_binds_its_tools(monkeypatch):
    monkeypatch.setenv("SKIP_MCP", "false")
    tool = MagicMock()
    tool.name = "get_printers"

    with (
        patch("src.agents.base_agent.init_chat_model") as init,
        patch("src.agents.prusa_agent.load_mcp_tools", return_value=[tool]),
    ):
        # bind_tools on a real model would choke on a MagicMock tool.
        init.return_value.bind_tools.return_value = MagicMock()
        agent = PrusaAgent()

    assert [t.name for t in agent.tools] == ["get_printers"]
    assert "get_printers" in agent.tools_by_name


@pytest.mark.unit
def test_admin_login_tool_is_not_exposed_to_the_agent(monkeypatch):
    monkeypatch.setenv("SKIP_MCP", "false")
    login_tool = MagicMock()
    login_tool.name = "connect_login"
    printer_tool = MagicMock()
    printer_tool.name = "get_printers"

    with (
        patch("src.agents.base_agent.init_chat_model") as init,
        patch(
            "src.agents.prusa_agent.load_mcp_tools",
            return_value=[login_tool, printer_tool],
        ),
    ):
        init.return_value.bind_tools.return_value = MagicMock()
        agent = PrusaAgent()

    assert [tool.name for tool in agent.tools] == ["get_printers"]
    assert "connect_login" not in agent.tools_by_name


@pytest.mark.unit
def test_the_client_url_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("SKIP_MCP", "false")
    monkeypatch.setenv("PRUSA_MCP_URL", "http://prusa-mcp-server:8765")

    with patch("src.agents.prusa_agent.load_mcp_tools", return_value=[]):
        agent = PrusaAgent()

    assert agent.mcp_client is not None
    assert agent.mcp_client.server_url == "http://prusa-mcp-server:8765"


# ============================================================================
# TOOL-LESS AGENT GUARDS (inherited from BaseAgent)
# ============================================================================


@pytest.mark.unit
def test_a_toolless_agent_ends_instead_of_looping():
    """Without this the turn costs ~21 LLM calls to say the printer is down.

    This guard used to be duplicated in PrusaAgent because it reimplemented the
    graph. It is BaseAgent's now, and this test proves the inherited one fires.
    """
    agent = PrusaAgent(skip_mcp=True)
    msg = AIMessage(
        content="", tool_calls=[{"name": "get_printers", "args": {}, "id": "1"}]
    )

    assert agent._should_continue({"messages": [msg], "llm_calls": 1}) == "__end__"


@pytest.mark.unit
def test_an_agent_with_tools_still_routes_to_them():
    agent = PrusaAgent(skip_mcp=True)
    agent.tools = [MagicMock()]
    msg = AIMessage(
        content="", tool_calls=[{"name": "get_printers", "args": {}, "id": "1"}]
    )

    assert agent._should_continue({"messages": [msg], "llm_calls": 1}) == "tool_node"


@pytest.mark.unit
def test_hallucinated_tool_calls_never_enter_the_history():
    """Left in, scorers count them and OpenAI rejects the next request."""
    with patch("src.agents.base_agent.init_chat_model") as init:
        llm = MagicMock()
        llm.bind_tools.return_value = llm
        llm.invoke.return_value = AIMessage(
            content="", tool_calls=[{"name": "get_printers", "args": {}, "id": "1"}]
        )
        init.return_value = llm
        agent = PrusaAgent(skip_mcp=True)

        result = agent._llm_call(
            {"messages": [HumanMessage(content="list printers")], "llm_calls": 0}
        )

    assert result["messages"][0].tool_calls == []


# ============================================================================
# AGENT GRAPH TESTS
# ============================================================================


@pytest.mark.unit
def test_build_agent_creates_graph():
    """Test that _build_agent creates a compiled graph with BaseAgent's shape."""
    agent = PrusaAgent(skip_mcp=True)

    assert agent.agent is not None
    assert hasattr(agent.agent, "invoke")

    nodes = set(agent.agent.get_graph().nodes)
    assert {"llm_call", "tool_node", "clarification_response"} <= nodes
    # The bespoke graph is gone.
    assert "summarize" not in nodes
    assert "agent" not in nodes


@pytest.mark.unit
def test_invoke_method():
    """Test the invoke method calls the agent graph."""
    with patch("src.agents.base_agent.init_chat_model") as mock_init:
        mock_llm = MagicMock()
        mock_init.return_value = mock_llm

        agent = PrusaAgent(skip_mcp=True)

        # Mock the compiled agent
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {"messages": [AIMessage(content="Response")]}
        agent.agent = mock_agent

        state = {"messages": [HumanMessage(content="Hello")]}
        config = {"configurable": {"thread_id": "test"}}

        result = agent.invoke(state, config)

        mock_agent.invoke.assert_called_once_with(state, config)
        assert "messages" in result


# The nest_asyncio behaviour this file used to assert vacuously ("assert agent
# is not None") now lives with the code: the event-loop handling moved to
# src/tools/mcp_tools.py, and tests/test_tools/test_mcp_tools.py asserts that
# nest_asyncio.apply() is actually called on a running loop.
