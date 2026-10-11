"""
Comprehensive tests for the Supervisor Agent.

Tests cover:
- Initialization and configuration
- LLM-based routing with structured output
- Error handling and edge cases
- State management and conversation flow
- Agent delegation
- Integration workflows
"""

from unittest.mock import MagicMock, Mock, call, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from config import config
from src.agents.supervisor_agent import RouteDecision, SupervisorAgent, SupervisorState
from src.ui.message_processing import format_and_display_messages
from src.utils.response_recovery import is_answer_failure

# NOTE: this module used to stub engibench into ``sys.modules`` here ("mock heavy
# dependencies"). It never did anything -- the import above has already pulled in
# whatever it needed -- but it permanently replaced the cached real modules with
# MagicMocks for the rest of the session, so any *later* first-time import of an
# engibench submodule failed. Removed.


# ============================================================================
# TEST HELPERS
# ============================================================================


def create_mock_llm_with_structured_output(agent_name, reasoning="Test reasoning"):
    """Helper to create a mock LLM that supports with_structured_output."""
    mock_llm = MagicMock()
    mock_structured_llm = MagicMock()

    # Create a RouteDecision object
    route_decision = RouteDecision(agent=agent_name, reasoning=reasoning)
    mock_structured_llm.invoke.return_value = route_decision

    # Mock with_structured_output to return the structured LLM
    mock_llm.with_structured_output.return_value = mock_structured_llm

    return mock_llm


def create_mock_routing_llm(agent_name, reasoning="Test reasoning"):
    """Helper to create a mock routing LLM that returns RouteDecision."""
    mock_routing_llm = MagicMock()
    route_decision = RouteDecision(agent=agent_name, reasoning=reasoning)
    mock_routing_llm.invoke.return_value = route_decision
    return mock_routing_llm


@pytest.fixture
def _mock_agents():
    """Fixture to mock all agent dependencies."""
    with (
        patch("src.agents.supervisor_agent.EngineeringAgent") as mock_eng,
        patch("src.agents.supervisor_agent.HPCAgent") as mock_hpc,
        patch("src.agents.supervisor_agent.SearchAgent") as mock_search,
        patch("src.agents.supervisor_agent.RAGAgent") as mock_rag,
        patch("src.agents.supervisor_agent.ArXivAgent") as mock_arxiv,
        patch("src.agents.supervisor_agent.PrusaAgent") as mock_prusa,
        patch("src.agents.supervisor_agent.ExcalidrawAgent") as mock_excalidraw,
        patch("src.agents.supervisor_agent.CLIAgent") as mock_cli,
        patch("src.agents.supervisor_agent.init_chat_model") as mock_llm,
        patch("src.agents.supervisor_agent.get_checkpointer") as mock_cp,
    ):
        mock_llm_instance = MagicMock()
        mock_llm_instance.with_structured_output.return_value = MagicMock()
        mock_llm.return_value = mock_llm_instance
        mock_cp.return_value = None

        yield {
            "engineering": mock_eng,
            "hpc": mock_hpc,
            "search": mock_search,
            "rag": mock_rag,
            "arxiv": mock_arxiv,
            "prusa": mock_prusa,
            "excalidraw": mock_excalidraw,
            "cli": mock_cli,
            "init_chat_model": mock_llm,
        }


# ============================================================================
# INITIALIZATION TESTS
# ============================================================================


@pytest.mark.unit
def test_supervisor_agent_initialization(_mock_agents):
    """Test SupervisorAgent initialization with all components."""
    agent = SupervisorAgent()

    assert agent.graph is not None
    assert agent.llm is not None
    assert agent.routing_llm is not None
    assert hasattr(agent, "engineering_agent")
    assert hasattr(agent, "hpc_agent")
    assert hasattr(agent, "search_agent")
    assert hasattr(agent, "rag_agent")
    assert hasattr(agent, "arxiv_agent")
    assert hasattr(agent, "prusa_agent")
    assert hasattr(agent, "cli_agent")
    assert hasattr(agent.graph, "invoke")


@pytest.mark.unit
def test_supervisor_agent_custom_model(_mock_agents):
    """Test SupervisorAgent with custom model configuration."""
    agent = SupervisorAgent(model_name="gpt-4", temperature=0.5)

    assert agent.model_name == "gpt-4"
    assert agent.temperature == 0.5


@pytest.mark.unit
def test_ollama_routing_disables_reasoning_and_caps_generation(_mock_agents):
    """Local routing stays bounded instead of spending minutes thinking."""
    with (
        patch.object(config, "llm_router_model", None),
        patch.object(config, "llm_seed", None),
    ):
        agent = SupervisorAgent(model_name="ollama:qwen-test")
    decision = RouteDecision(agent="supervisor_response", reasoning="general")
    agent.routing_llm.invoke.return_value = decision
    messages = [{"role": "user", "content": "hello"}]

    result = agent._invoke_routing_llm(messages)

    assert result is decision
    agent.routing_llm.invoke.assert_called_once_with(messages)
    assert _mock_agents["init_chat_model"].call_args_list[0].kwargs == {
        "temperature": agent.temperature,
        "num_ctx": config.ollama_num_ctx,
        "reasoning": False,
        "num_predict": 1024,
    }
    assert _mock_agents["init_chat_model"].call_args_list[1].kwargs == {
        "temperature": config.llm_router_temperature,
        "num_ctx": config.ollama_num_ctx,
        "reasoning": False,
        "num_predict": 256,
    }
    assert _mock_agents["init_chat_model"].call_args_list[1].args == (
        "ollama:qwen-test",
    )


@pytest.mark.unit
def test_supervisor_uses_dedicated_router_model(_mock_agents):
    """The selected response model can share one lightweight router."""
    with patch.object(config, "llm_router_model", "ollama:router"):
        agent = SupervisorAgent(model_name="ollama:response")

    assert agent.router_model_name == "ollama:router"
    assert _mock_agents["init_chat_model"].call_args_list[1].args == ("ollama:router",)


@pytest.mark.unit
def test_ollama_routing_retries_missing_decision_without_changing_mode(_mock_agents):
    """An empty local route gets one identical bounded retry."""
    with patch.object(config, "llm_router_model", None):
        agent = SupervisorAgent(model_name="ollama:qwen-test")
    decision = RouteDecision(agent="supervisor_response", reasoning="general")
    agent.routing_llm.invoke.side_effect = [None, decision]
    messages = [{"role": "user", "content": "hello"}]

    result = agent._invoke_routing_llm(messages)

    assert result is decision
    assert agent.routing_llm.invoke.call_args_list == [
        call(messages),
        call(messages),
    ]


@pytest.mark.unit
@pytest.mark.parametrize("side_effect", [[None, None], [RuntimeError("bad route")] * 2])
def test_routing_failures_fall_back_to_safe_supervisor_response(
    _mock_agents, side_effect
):
    """Routing failures must not terminate an otherwise healthy user chat."""
    with patch.object(config, "llm_router_model", None):
        agent = SupervisorAgent(model_name="ollama:qwen-test")
    agent.routing_llm.invoke.side_effect = side_effect
    messages = [{"role": "user", "content": "hello"}]

    result = agent._invoke_routing_llm(messages)

    assert result.agent == "supervisor_response"
    assert agent.routing_llm.invoke.call_args_list == [call(messages), call(messages)]


@pytest.mark.unit
def test_supervisor_seed_propagation():
    """Test that supervisor passes seed to all sub-agents."""
    # Create supervisor without mocks so we can test real seed propagation
    with patch("src.agents.base_agent.init_chat_model") as mock_base_init:
        with patch("src.agents.supervisor_agent.init_chat_model") as mock_sup_init:
            # Mock the LLMs
            mock_llm = MagicMock()
            mock_llm.bind_tools = MagicMock(return_value=mock_llm)
            mock_llm.with_structured_output = MagicMock(return_value=mock_llm)
            mock_base_init.return_value = mock_llm
            mock_sup_init.return_value = mock_llm

            supervisor = SupervisorAgent(seed=456)

            # Check supervisor has seed
            assert supervisor.seed == 456

            # Check all sub-agents have seed
            assert supervisor.engineering_agent.seed == 456
            assert supervisor.hpc_agent.seed == 456
            assert supervisor.search_agent is not None
            assert supervisor.search_agent.seed == 456
            assert supervisor.rag_agent.seed == 456
            assert supervisor.arxiv_agent.seed == 456
            assert supervisor.cli_agent.seed == 456
            assert supervisor.prusa_agent.seed == 456


# ============================================================================
# ROUTING PROMPT TESTS
# ============================================================================


@pytest.mark.unit
def test_build_routing_prompt(_mock_agents):
    """Test routing prompt contains all agent names and routing guidelines."""
    agent = SupervisorAgent()
    prompt = agent._build_routing_prompt()

    # Check all agents are mentioned
    assert "engineering_agent" in prompt
    assert "hpc_agent" in prompt
    assert "search_agent" in prompt
    assert "rag_agent" in prompt
    assert "arxiv_agent" in prompt
    assert "prusa_agent" in prompt
    assert "cli_agent" in prompt
    assert "supervisor_response" in prompt

    # Check routing guidelines are present
    assert "documentation" in prompt.lower() or "how do i" in prompt.lower()


@pytest.mark.unit
def test_routing_prompt_contains_keywords(_mock_agents):
    """Test that routing prompt contains important domain keywords."""
    agent = SupervisorAgent()
    prompt = agent._build_routing_prompt()

    # Engineering keywords
    assert "optimization" in prompt.lower()
    assert "topology" in prompt.lower()

    # HPC keywords
    assert "slurm" in prompt.lower()
    assert "cluster" in prompt.lower()

    # Prusa keywords
    assert "printer" in prompt.lower()


# ============================================================================
# ROUTING TESTS - LLM-based decision making
# ============================================================================


@pytest.mark.unit
def test_supervisor_node_already_routed(_mock_agents):
    """Test supervisor always re-evaluates via LLM (loop-back architecture)."""
    mock_llm = create_mock_llm_with_structured_output(
        "FINISH", "Task already completed"
    )

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm):
        agent = SupervisorAgent()

        state = SupervisorState(
            messages=[HumanMessage(content="test")], next="engineering_agent"
        )
        result = agent._supervisor_node(state)

        # With loop-back, supervisor always invokes LLM to re-evaluate
        assert result["next"] == "FINISH"


@pytest.mark.unit
def test_supervisor_routes_to_engineering_with_realistic_response():
    """Test supervisor routes optimization queries to engineering agent."""
    mock_llm = create_mock_llm_with_structured_output(
        "engineering_agent", "User asked about beam optimization"
    )

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm):
        agent = SupervisorAgent()

        state = {
            "messages": [
                HumanMessage(
                    content="Optimize my beam design with 35% volume constraint"
                )
            ],
            "next": "",
        }

        result = agent._supervisor_node(state)

        assert result["next"] == "engineering_agent"
        assert "messages" in result


@pytest.mark.unit
def test_supervisor_routes_to_hpc(_mock_agents):
    """Test routing to HPC agent for cluster operations."""
    agent = SupervisorAgent()
    agent.routing_llm = create_mock_routing_llm("hpc_agent", "HPC job submission")

    state = SupervisorState(
        messages=[HumanMessage(content="Submit job.slurm to cluster")], next=""
    )
    result = agent._supervisor_node(state)

    assert result["next"] == "hpc_agent"


@pytest.mark.unit
def test_supervisor_routes_to_search_for_research_queries():
    """Test supervisor routes web research queries to search agent."""
    test_cases = [
        "Search for topology optimization papers from 2024",
        "Find research on SIMP method",
        "What are the latest papers on structural optimization?",
    ]

    for query in test_cases:
        mock_llm = create_mock_llm_with_structured_output(
            "search_agent", f"Research query: {query}"
        )

        with patch(
            "src.agents.supervisor_agent.init_chat_model", return_value=mock_llm
        ):
            agent = SupervisorAgent()

            state = {
                "messages": [HumanMessage(content=query)],
                "next": "",
            }

            result = agent._supervisor_node(state)
            assert result["next"] == "search_agent", f"Failed for query: {query}"


@pytest.mark.unit
def test_supervisor_routes_to_rag(_mock_agents):
    """Test routing to RAG agent for documentation queries."""
    agent = SupervisorAgent()
    agent.routing_llm = create_mock_routing_llm("rag_agent", "Documentation query")

    state = SupervisorState(
        messages=[HumanMessage(content="How do I submit a job on Euler?")], next=""
    )
    result = agent._supervisor_node(state)

    assert result["next"] == "rag_agent"


@pytest.mark.unit
def test_supervisor_routes_to_arxiv(_mock_agents):
    """Test routing to ArXiv agent for paper searches."""
    agent = SupervisorAgent()
    agent.routing_llm = create_mock_routing_llm("arxiv_agent", "ArXiv paper search")

    state = SupervisorState(
        messages=[HumanMessage(content="Find papers about transformers on ArXiv")],
        next="",
    )
    result = agent._supervisor_node(state)

    assert result["next"] == "arxiv_agent"


@pytest.mark.unit
def test_supervisor_routes_to_prusa(_mock_agents):
    """Test routing to Prusa agent for printer management."""
    agent = SupervisorAgent()
    agent.routing_llm = create_mock_routing_llm("prusa_agent", "Printer management")

    state = SupervisorState(
        messages=[HumanMessage(content="Check printer status")], next=""
    )
    result = agent._supervisor_node(state)

    assert result["next"] == "prusa_agent"


@pytest.mark.unit
def test_supervisor_routes_to_cli_for_system_queries():
    """Test supervisor routes CLI commands and app opening to CLI agent."""
    mock_llm = create_mock_llm_with_structured_output("cli_agent", "CLI operation")

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm):
        agent = SupervisorAgent()

        state = {
            "messages": [HumanMessage(content="open PrusaSlicer")],
            "next": "",
        }

        result = agent._supervisor_node(state)
        assert result["next"] == "cli_agent"


@pytest.mark.unit
def test_supervisor_responds_directly_for_capability_questions():
    """Test supervisor answers capability/help questions directly."""
    test_cases = [
        "What can you do?",
        "How do I use this system?",
        "Tell me about your capabilities",
    ]

    for query in test_cases:
        mock_llm = create_mock_llm_with_structured_output(
            "supervisor_response", "General capability question"
        )

        with patch(
            "src.agents.supervisor_agent.init_chat_model", return_value=mock_llm
        ):
            agent = SupervisorAgent()

            state = {
                "messages": [HumanMessage(content=query)],
                "next": "",
            }

            result = agent._supervisor_node(state)
            assert result["next"] == "supervisor_response", f"Failed for query: {query}"


@pytest.mark.unit
@pytest.mark.parametrize(
    "agent_name,query",
    [
        ("engineering_agent", "Optimize a cantilever beam"),
        ("search_agent", "Find papers on topology optimization"),
        ("hpc_agent", "Submit job to cluster"),
        ("cli_agent", "List simulation files"),
        ("rag_agent", "How does SLURM work?"),
        ("supervisor_response", "What can you do?"),
    ],
)
def test_supervisor_routing_parametrized(agent_name, query):
    """Parametrized test for different routing scenarios."""
    mock_llm = create_mock_llm_with_structured_output(
        agent_name, f"Route to {agent_name}"
    )

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm):
        agent = SupervisorAgent()

        state = {
            "messages": [HumanMessage(content=query)],
            "next": "",
        }

        result = agent._supervisor_node(state)
        assert result["next"] == agent_name


# ============================================================================
# ERROR HANDLING TESTS
# ============================================================================


@pytest.mark.unit
def test_supervisor_handles_invalid_agent_name():
    """A malformed structured route falls back instead of crashing the chat."""
    from pydantic import ValidationError

    mock_llm = MagicMock()
    mock_structured_llm = MagicMock()

    mock_structured_llm.invoke.side_effect = ValidationError.from_exception_data(
        "ValidationError",
        [
            {
                "type": "literal_error",
                "loc": ("agent",),
                "msg": "Invalid agent name",
                "input": "invalid_agent",
                "ctx": {
                    "expected": "'engineering_agent', 'hpc_agent', 'search_agent', 'rag_agent', 'arxiv_agent', 'prusa_agent', 'excalidraw_agent', 'cli_agent' or 'supervisor_response'"
                },
            }
        ],
    )
    mock_llm.with_structured_output.return_value = mock_structured_llm

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm):
        agent = SupervisorAgent()

        state = {
            "messages": [HumanMessage(content="Do something")],
            "next": "",
        }

        result = agent._supervisor_node(state)

    assert result["next"] == "supervisor_response"
    assert mock_structured_llm.invoke.call_count == 2


@pytest.mark.unit
def test_supervisor_handles_empty_message_list():
    """Test supervisor handles empty message list gracefully."""
    mock_llm = create_mock_llm_with_structured_output(
        "supervisor_response", "Empty message"
    )

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm):
        agent = SupervisorAgent()

        state = {
            "messages": [],
            "next": "",
        }

        try:
            result = agent._supervisor_node(state)
            assert "next" in result
        except Exception as e:
            pytest.fail(f"Should handle empty messages gracefully, but raised: {e}")


@pytest.mark.unit
def test_supervisor_handles_very_long_message():
    """Test supervisor handles very long input messages."""
    mock_llm = create_mock_llm_with_structured_output(
        "engineering_agent", "Long optimization request"
    )

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm):
        agent = SupervisorAgent()

        long_content = "Optimize my beam " + "with many constraints " * 1000

        state = {
            "messages": [HumanMessage(content=long_content)],
            "next": "",
        }

        result = agent._supervisor_node(state)
        assert result["next"] == "engineering_agent"


# ============================================================================
# STATE MANAGEMENT TESTS
# ============================================================================


@pytest.mark.unit
def test_supervisor_returns_empty_messages_with_routing():
    """Test supervisor returns empty messages (state managed by add_messages reducer)."""
    mock_llm = create_mock_llm_with_structured_output(
        "engineering_agent", "Optimization request"
    )

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm):
        agent = SupervisorAgent()

        initial_messages = [
            HumanMessage(content="First message"),
            AIMessage(content="First response"),
            HumanMessage(content="Optimize my beam"),
        ]

        state = {
            "messages": initial_messages,
            "next": "",
        }

        result = agent._supervisor_node(state)

        # Supervisor returns empty messages (add_messages handles state)
        assert result.get("messages", []) == []
        assert result.get("next") == "engineering_agent"


@pytest.mark.unit
def test_supervisor_finish_emits_final_response_aimessage():
    """FINISH with non-empty final_response must emit an AIMessage to the UI.

    Regression: a duplicate user question caused the routing LLM to pick FINISH
    immediately, but no AIMessage was appended — the Streamlit UI rendered a
    blank reply. The fix asks the LLM to populate `final_response` and emits it
    as an AIMessage so the user sees a reply.
    """
    mock_llm = MagicMock()
    mock_routing_llm = MagicMock()
    mock_routing_llm.invoke.return_value = RouteDecision(
        agent="FINISH",
        reasoning="User repeated an already-completed request",
        final_response="You already exported that — STL is at outputs/beam.stl.",
    )
    mock_llm.with_structured_output.return_value = mock_routing_llm

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm):
        agent = SupervisorAgent()

        state = SupervisorState(
            messages=[HumanMessage(content="export the design to STL")], next=""
        )
        result = agent._supervisor_node(state)

        assert result["next"] == "FINISH"
        assert len(result["messages"]) == 1
        msg = result["messages"][0]
        assert isinstance(msg, AIMessage)
        assert msg.content == (
            "You already exported that — STL is at outputs/beam.stl."
        )


@pytest.mark.unit
def test_supervisor_finish_with_empty_final_response_emits_no_message():
    """FINISH with empty final_response must not append a message.

    Preserves existing behavior for the common case where FINISH follows a
    sub-agent that already produced a reply — we don't want a redundant
    supervisor message tacked on.
    """
    mock_llm = MagicMock()
    mock_routing_llm = MagicMock()
    mock_routing_llm.invoke.return_value = RouteDecision(
        agent="FINISH",
        reasoning="All steps complete; sub-agent already replied",
        final_response="",
    )
    mock_llm.with_structured_output.return_value = mock_routing_llm

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm):
        agent = SupervisorAgent()

        state = SupervisorState(
            messages=[
                HumanMessage(content="optimize a beam"),
                AIMessage(content="Optimization complete. Result saved."),
            ],
            next="",
        )
        result = agent._supervisor_node(state)

        assert result["next"] == "FINISH"
        assert result.get("messages", []) == []


@pytest.mark.unit
def test_supervisor_finish_fallback_when_llm_omits_final_response():
    """Safety net: empty/whitespace final_response + no sub-agent reply this
    turn must still surface a minimal AIMessage so the UI never renders blank.

    Triggered when the routing LLM forgets to populate final_response while
    picking FINISH at entry (e.g., on a duplicate question). Detection signal
    is "last message in state is a HumanMessage", meaning nothing has replied
    to the user yet this turn.
    """
    mock_llm = MagicMock()
    mock_routing_llm = MagicMock()
    mock_routing_llm.invoke.return_value = RouteDecision(
        agent="FINISH",
        reasoning="User repeated an already-completed request",
        final_response="   ",  # whitespace-only — would render blank
    )
    mock_llm.with_structured_output.return_value = mock_routing_llm

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm):
        agent = SupervisorAgent()

        state = SupervisorState(
            messages=[HumanMessage(content="export the design to STL")], next=""
        )
        result = agent._supervisor_node(state)

        assert result["next"] == "FINISH"
        assert len(result["messages"]) == 1
        msg = result["messages"][0]
        assert isinstance(msg, AIMessage)
        assert isinstance(msg.content, str)
        assert msg.content.strip() != ""


@pytest.mark.unit
def test_supervisor_non_finish_route_ignores_final_response():
    """final_response set on a non-FINISH route must not surface as an AIMessage.

    Defensive: only the FINISH branch should emit final_response. If the LLM
    erroneously fills it while routing to a sub-agent, the supervisor must
    still delegate cleanly and only emit the scoped task instruction.
    """
    mock_llm = MagicMock()
    mock_routing_llm = MagicMock()
    mock_routing_llm.invoke.return_value = RouteDecision(
        agent="engineering_agent",
        reasoning="Optimization request",
        task_instruction="Run the topology optimization.",
        final_response="this should not be surfaced",
    )
    mock_llm.with_structured_output.return_value = mock_routing_llm

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm):
        agent = SupervisorAgent()

        state = SupervisorState(
            messages=[HumanMessage(content="optimize a beam")], next=""
        )
        result = agent._supervisor_node(state)

        assert result["next"] == "engineering_agent"
        # Only the scoped HumanMessage instruction should be present — no AIMessage
        assert all(not isinstance(m, AIMessage) for m in result["messages"])
        assert not any(
            "this should not be surfaced" in getattr(m, "content", "")
            for m in result["messages"]
        )


@pytest.mark.unit
def test_supervisor_handles_multi_turn_conversation():
    """Test supervisor handles context from previous conversation turns."""
    # First turn
    mock_llm1 = create_mock_llm_with_structured_output(
        "engineering_agent", "Optimization request"
    )

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm1):
        agent = SupervisorAgent()

        state1 = {
            "messages": [HumanMessage(content="Optimize a beam")],
            "next": "",
        }
        result1 = agent._supervisor_node(state1)
        assert result1["next"] == "engineering_agent"

    # Second turn
    mock_llm2 = create_mock_llm_with_structured_output("search_agent", "Search request")

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm2):
        agent = SupervisorAgent()

        state2 = {
            "messages": [
                HumanMessage(content="Optimize a beam"),
                AIMessage(content="I've optimized it"),
                HumanMessage(content="Now search for similar papers"),
            ],
            "next": "",
        }
        result2 = agent._supervisor_node(state2)
        assert result2["next"] == "search_agent"


# ============================================================================
# AGENT NODE TESTS
# ============================================================================


@pytest.mark.unit
def test_engineering_node(_mock_agents):
    """Test engineering node delegation."""
    agent = SupervisorAgent()
    agent.engineering_agent = MagicMock()
    agent.engineering_agent.invoke.return_value = {
        "messages": [HumanMessage(content="test"), AIMessage(content="result")]
    }

    state = SupervisorState(messages=[HumanMessage(content="test")], next="")
    result = agent._engineering_node(state)

    assert "messages" in result
    assert result["next"] == ""


@pytest.mark.unit
def test_hpc_node(_mock_agents):
    """Test HPC node delegation."""
    agent = SupervisorAgent()
    agent.hpc_agent = MagicMock()
    agent.hpc_agent.invoke.return_value = {
        "messages": [HumanMessage(content="test"), AIMessage(content="result")]
    }

    state = SupervisorState(messages=[HumanMessage(content="test")], next="")
    result = agent._hpc_node(state)

    assert "messages" in result
    assert result["next"] == ""


@pytest.mark.unit
def test_hpc_node_salvages_partial_trace_on_recursion_limit(_mock_agents):
    """If the HPC agent hits its recursion limit, _hpc_node recovers the partial
    conversation from the checkpointer (get_state) instead of letting the trial die."""
    from langgraph.errors import GraphRecursionError

    agent = SupervisorAgent()
    agent.hpc_agent = MagicMock()
    agent.hpc_agent.invoke.side_effect = GraphRecursionError("recursion limit")
    # The checkpointer still holds the accumulated trace (input + the agent's work).
    snapshot = MagicMock()
    snapshot.values = {
        "messages": [
            HumanMessage(content="train"),
            AIMessage(
                content="",
                tool_calls=[{"id": "s", "name": "submit_slurm_job", "args": {}}],
            ),
            ToolMessage(
                content="{'status': 'success', 'job_id': '1'}",
                tool_call_id="s",
                name="submit_slurm_job",
            ),
        ]
    }
    agent.hpc_agent.agent.get_state.return_value = snapshot

    state = SupervisorState(messages=[HumanMessage(content="train")], next="")
    result = agent._hpc_node(state)  # must not raise

    # The salvaged work (everything past the 1 input message) is surfaced.
    names = [getattr(m, "name", None) for m in result["messages"]]
    assert "submit_slurm_job" in names
    assert result["next"] == ""
    agent.hpc_agent.agent.get_state.assert_called_once()


@pytest.mark.unit
def test_hpc_node_recursion_salvage_falls_back_when_get_state_fails(_mock_agents):
    """If even the checkpointer read fails, _hpc_node falls back to the input messages
    (no new work) rather than raising and losing the trial."""
    from langgraph.errors import GraphRecursionError

    agent = SupervisorAgent()
    agent.hpc_agent = MagicMock()
    agent.hpc_agent.invoke.side_effect = GraphRecursionError("recursion limit")
    agent.hpc_agent.agent.get_state.side_effect = RuntimeError("checkpointer gone")

    state = SupervisorState(messages=[HumanMessage(content="train")], next="")
    result = agent._hpc_node(state)  # must not raise

    assert "messages" in result
    assert result["next"] == ""


@pytest.mark.unit
def test_search_node(_mock_agents):
    """Test search node delegation."""
    agent = SupervisorAgent()
    agent.search_agent = MagicMock()
    agent.search_agent.invoke.return_value = {
        "messages": [HumanMessage(content="test"), AIMessage(content="result")]
    }

    state = SupervisorState(messages=[HumanMessage(content="test")], next="")
    result = agent._search_node(state)

    assert "messages" in result
    assert result["next"] == ""


@pytest.mark.unit
def test_supervisor_response_node(_mock_agents):
    """Test supervisor response node for capability questions."""
    agent = SupervisorAgent()
    agent.llm = MagicMock()
    agent.llm.invoke.return_value = MagicMock(content="I can help with...")

    state = SupervisorState(
        messages=[HumanMessage(content="what can you do?")], next=""
    )
    result = agent._supervisor_response_node(state)

    assert "messages" in result
    assert len(result["messages"]) == 1
    assert isinstance(result["messages"][0], AIMessage)
    assert result["next"] == "FINISH"


# ============================================================================
# INVOKE & GRAPH TESTS
# ============================================================================


@pytest.mark.unit
@pytest.mark.parametrize("router_failed", [False, True])
@pytest.mark.parametrize("recovery_fails", [False, True])
def test_local_supervisor_reply_is_visible_after_suggestions_only(
    _mock_agents, router_failed, recovery_fails
):
    agent = SupervisorAgent(model_name="ollama:test")
    state = SupervisorState(
        messages=[HumanMessage(content="What can you do?")], next=""
    )
    if router_failed:
        agent.routing_llm.invoke.side_effect = RuntimeError("router failed")
        route = agent._supervisor_node(state)
        assert route["next"] == "supervisor_response"
    hidden = AIMessage(content="suggested_prompts\nSearch again\nRead more\n")
    agent.llm.invoke.side_effect = [
        hidden,
        hidden if recovery_fails else AIMessage(content="I can search documentation."),
    ]
    result = agent._supervisor_response_node(state)
    reply = result["messages"][0]
    assert is_answer_failure(reply) == recovery_fails
    assert not reply.tool_calls
    assert agent.llm.invoke.call_count == 2
    assert result["next"] == "FINISH"
    with (
        patch("src.ui.message_processing.st"),
        patch("src.ui.message_processing.display_response_media"),
    ):
        rendered, _ = format_and_display_messages([reply])
    assert rendered.strip()


@pytest.mark.unit
def test_local_supervisor_finish_suggestions_only_is_recovered(_mock_agents):
    agent = SupervisorAgent(model_name="ollama:test")
    agent.routing_llm.invoke.return_value = RouteDecision(
        agent="FINISH",
        reasoning="Done",
        final_response="```suggested_prompts\nRead more\n```",
    )
    agent.llm.invoke.return_value = AIMessage(content="Here is the result.")
    result = agent._supervisor_node(
        SupervisorState(messages=[HumanMessage(content="Summarize")], next="")
    )
    assert result["messages"][-1].content == "Here is the result."
    agent.llm.invoke.assert_called_once()


@pytest.mark.unit
def test_invoke_with_messages_state(_mock_agents):
    """Test invoke with MessagesState format."""
    agent = SupervisorAgent()
    agent.graph = MagicMock()
    agent.graph.invoke.return_value = {"messages": [AIMessage(content="response")]}

    state = {"messages": [HumanMessage(content="test")]}
    config = {"configurable": {"thread_id": "test"}}

    result = agent.invoke(state, config)

    assert "messages" in result


@pytest.mark.unit
def test_invoke_with_supervisor_state(_mock_agents):
    """Test invoke with SupervisorState format."""
    agent = SupervisorAgent()
    agent.graph = MagicMock()
    agent.graph.invoke.return_value = {"messages": [AIMessage(content="response")]}

    state = {"messages": [HumanMessage(content="test")], "next": ""}
    config = {"configurable": {"thread_id": "test"}}

    result = agent.invoke(state, config)

    assert "messages" in result


@pytest.mark.unit
def test_invoke_resume_from_interrupt(_mock_agents):
    """Test invoke with None state (resume from interrupt)."""
    agent = SupervisorAgent()
    agent.graph = MagicMock()
    agent.graph.invoke.return_value = {"messages": [AIMessage(content="response")]}

    config = {"configurable": {"thread_id": "test"}}

    result = agent.invoke(None, config)

    agent.graph.invoke.assert_called_once_with(None, config)
    assert "messages" in result


@pytest.mark.unit
def test_build_graph_creates_graph(_mock_agents):
    """Test that _build_graph creates a compiled graph."""
    agent = SupervisorAgent()

    assert agent.graph is not None
    assert hasattr(agent.graph, "invoke")


# ============================================================================
# INTEGRATION TESTS
# ============================================================================


@pytest.mark.integration
def test_supervisor_full_routing_workflow():
    """Test complete workflow from user input to agent selection."""
    mock_llm = create_mock_llm_with_structured_output(
        "engineering_agent", "User wants beam optimization"
    )

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm):
        agent = SupervisorAgent()

        # Mock sub-agents
        agent.engineering_agent = Mock(
            return_value={
                "messages": [AIMessage(content="Engineering work done")],
                "next": "FINISH",
            }
        )

        initial_state = {
            "messages": [
                HumanMessage(content="Optimize my beam with volume constraint")
            ],
            "next": "",
        }

        result = agent._supervisor_node(initial_state)

        assert result["next"] == "engineering_agent"
        assert "messages" in result


@pytest.mark.unit
def test_supervisor_routing_is_deterministic():
    """Test that same input produces same routing decision."""
    mock_llm = create_mock_llm_with_structured_output(
        "engineering_agent", "Optimization request"
    )

    with patch("src.agents.supervisor_agent.init_chat_model", return_value=mock_llm):
        state = {
            "messages": [HumanMessage(content="Optimize my beam")],
            "next": "",
        }

        # Use fresh agents to avoid internal loop-detection state carrying over
        agent1 = SupervisorAgent()
        result1 = agent1._supervisor_node(state)

        agent2 = SupervisorAgent()
        result2 = agent2._supervisor_node(state)

        assert result1["next"] == result2["next"]


# ============================================================================
# MORE_STEPS_AFTER / ROUTE-AFTER-AGENT TESTS
# ============================================================================


@pytest.mark.unit
def test_route_after_agent_ends_when_no_followup(_mock_agents):
    """Single-task: agent used tools + more_steps_after=False → END directly."""
    agent = SupervisorAgent()
    # Simulate: agent used tools, supervisor said no followup
    agent._last_delegation_had_tools = True
    agent._expects_followup = False

    state = SupervisorState(messages=[HumanMessage(content="test")], next="")
    result = agent._route_after_agent(state)

    assert result == "__end__"  # langgraph.graph.END == "__end__"


@pytest.mark.unit
def test_route_after_agent_returns_to_supervisor_when_followup(_mock_agents):
    """Multi-step: agent used tools + more_steps_after=True → supervisor."""
    agent = SupervisorAgent()
    agent._last_delegation_had_tools = True
    agent._expects_followup = True

    state = SupervisorState(messages=[HumanMessage(content="test")], next="")
    result = agent._route_after_agent(state)

    assert result == "supervisor"


@pytest.mark.unit
def test_route_after_agent_ends_when_no_tools(_mock_agents):
    """Agent produced no tool calls → END regardless of more_steps_after."""
    agent = SupervisorAgent()
    agent._last_delegation_had_tools = False
    agent._expects_followup = True  # even True shouldn't matter

    state = SupervisorState(messages=[HumanMessage(content="test")], next="")
    result = agent._route_after_agent(state)

    assert result == "__end__"


@pytest.mark.unit
def test_more_steps_after_defaults_to_false(_mock_agents):
    """RouteDecision.more_steps_after defaults to False → END after tools."""
    agent = SupervisorAgent()

    # Simulate supervisor routing with default more_steps_after
    route_decision = RouteDecision(
        agent="engineering_agent",
        reasoning="Optimization task",
    )
    assert route_decision.more_steps_after is False


@pytest.mark.unit
def test_supervisor_node_sets_expects_followup_from_route_decision(_mock_agents):
    """Supervisor node stores more_steps_after in _expects_followup."""
    agent = SupervisorAgent()

    # Mock routing LLM to return more_steps_after=True (multi-step)
    route_decision = RouteDecision(
        agent="rag_agent",
        reasoning="Need to find params first",
        task_instruction="Find volfrac in the paper",
        more_steps_after=True,
    )
    mock_routing_llm = MagicMock()
    mock_routing_llm.invoke.return_value = route_decision
    agent.routing_llm = mock_routing_llm

    state = SupervisorState(
        messages=[HumanMessage(content="Find params and optimize")], next=""
    )
    agent._supervisor_node(state)

    assert agent._expects_followup is True


@pytest.mark.unit
def test_supervisor_node_sets_expects_followup_false_for_single_task(_mock_agents):
    """Supervisor node stores more_steps_after=False for single tasks."""
    agent = SupervisorAgent()

    route_decision = RouteDecision(
        agent="engineering_agent",
        reasoning="Simple optimization",
        more_steps_after=False,
    )
    mock_routing_llm = MagicMock()
    mock_routing_llm.invoke.return_value = route_decision
    agent.routing_llm = mock_routing_llm

    state = SupervisorState(messages=[HumanMessage(content="Optimize a beam")], next="")
    agent._supervisor_node(state)

    assert agent._expects_followup is False


@pytest.mark.unit
def test_skip_arxiv_routes_back_to_supervisor(_mock_agents):
    """SKIP_ARXIV bypass should route back to supervisor for re-routing."""
    agent = SupervisorAgent()

    with patch.dict("os.environ", {"SKIP_ARXIV": "true"}):
        state = SupervisorState(
            messages=[HumanMessage(content="Search arxiv")], next=""
        )
        agent._arxiv_node(state)

        # SKIP_ARXIV sets _last_delegation_had_tools=True so supervisor
        # can re-route (typically to rag_agent). The expects_followup
        # flag should not prevent this.
        assert agent._last_delegation_had_tools is True


# ============================================================================
# LOOP DETECTION TESTS
# ============================================================================


@pytest.mark.unit
def test_loop_detection_triggers_redirect(_mock_agents):
    """Same agent routed consecutively triggers a redirect retry."""
    agent = SupervisorAgent()
    # Simulate: engineering was already routed once
    agent._last_routed_agent = "engineering_agent"
    agent._consecutive_same_agent_count = 0

    # First call returns engineering_agent (same agent → count becomes 1 == threshold)
    # Redirect retry returns search_agent (different agent → redirect succeeds)
    first_decision = RouteDecision(agent="engineering_agent", reasoning="first")
    retry_decision = RouteDecision(agent="search_agent", reasoning="redirect")
    agent.routing_llm = MagicMock()
    agent.routing_llm.invoke.side_effect = [first_decision, retry_decision]

    state = SupervisorState(messages=[HumanMessage(content="optimize beam")], next="")
    result = agent._supervisor_node(state)

    # Should have been redirected — next agent is "search_agent", not "engineering_agent"
    assert result["next"] == "search_agent"
    # routing_llm.invoke called twice (original + retry)
    assert agent.routing_llm.invoke.call_count == 2
    # Counter was reset after successful redirect
    assert agent._consecutive_same_agent_count == 0


@pytest.mark.unit
def test_loop_detection_redirect_fails_forces_finish(_mock_agents):
    """If redirect still picks the same agent, force FINISH."""
    agent = SupervisorAgent()
    agent._last_routed_agent = "engineering_agent"
    agent._consecutive_same_agent_count = 0

    # Both calls return engineering_agent — redirect fails
    decision = RouteDecision(agent="engineering_agent", reasoning="stuck")
    agent.routing_llm = MagicMock()
    agent.routing_llm.invoke.return_value = decision

    state = SupervisorState(messages=[HumanMessage(content="optimize beam")], next="")
    result = agent._supervisor_node(state)

    assert result["next"] == "FINISH"
    assert agent._consecutive_same_agent_count == 0
    assert agent._last_routed_agent is None


@pytest.mark.unit
def test_loop_detection_counter_resets_on_different_agent(_mock_agents):
    """Routing to a different agent resets the consecutive counter."""
    agent = SupervisorAgent()
    agent._last_routed_agent = "engineering_agent"
    agent._consecutive_same_agent_count = 0

    decision = RouteDecision(agent="search_agent", reasoning="different")
    agent.routing_llm = MagicMock()
    agent.routing_llm.invoke.return_value = decision

    state = SupervisorState(messages=[HumanMessage(content="search papers")], next="")
    agent._supervisor_node(state)

    assert agent._consecutive_same_agent_count == 0
    assert agent._last_routed_agent == "search_agent"


# ---------------------------------------------------------------------------
# a printer agent with no tools (#384 follow-up)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_prusa_node_answers_when_the_printer_server_is_unreachable(_mock_agents):
    """A tool-less printer agent replies with nothing at all.

    Measured against a real provider: with no tools the model's entire response
    is a tool call, which BaseAgent's guard strips, leaving an empty message.
    The user asks about printers and gets a blank reply. Bypass instead.
    """
    agent = SupervisorAgent()
    agent.prusa_agent = MagicMock()
    agent.prusa_agent.tools = []

    state = SupervisorState(messages=[HumanMessage(content="my printers?")], next="")
    result = agent._prusa_node(state)

    agent.prusa_agent.invoke.assert_not_called()
    assert len(result["messages"]) == 1
    assert "not available" in result["messages"][0].content
    # System bypass, not an idle agent: the supervisor must be free to re-route
    # rather than treat this as a delegation that achieved nothing.
    assert agent._last_delegation_had_tools is True


@pytest.mark.unit
def test_prusa_node_still_delegates_when_tools_are_present(_mock_agents):
    agent = SupervisorAgent()
    agent.prusa_agent = MagicMock()
    agent.prusa_agent.tools = [MagicMock()]
    agent.prusa_agent.invoke.return_value = {
        "messages": [HumanMessage(content="my printers?"), AIMessage(content="MK4")]
    }

    state = SupervisorState(messages=[HumanMessage(content="my printers?")], next="")
    result = agent._prusa_node(state)

    agent.prusa_agent.invoke.assert_called_once()
    assert result["messages"][-1].content == "MK4"


@pytest.mark.unit
def test_the_capability_block_is_left_in_the_routing_prompt(_mock_agents):
    """Deliberately NOT the canvas treatment.

    Stripping the block would rewrite the routing prompt for every benchmark
    run -- evals set SKIP_MCP=true, so the agent is tool-less there -- and move
    routing numbers that are meant to stay comparable across runs. The bypass
    lives in the node instead.
    """
    agent = SupervisorAgent()
    agent.prusa_agent = MagicMock()
    agent.prusa_agent.tools = []

    assert "prusa_agent" in agent._build_routing_prompt()


@pytest.mark.unit
def test_prusa_node_salvages_partial_trace_on_recursion_limit(_mock_agents):
    """Same protection _hpc_node has had; nothing bounds this graph either.

    The 20-call budget the agent used to carry never bounded the tool loop (it
    was checked only after the pending-tool-call branch), so the exposure is
    unchanged -- but LangGraph's default limit is 10007 steps, so a runaway
    loop burns thousands of LLM calls before raising.
    """
    from langgraph.errors import GraphRecursionError

    agent = SupervisorAgent()
    agent.prusa_agent = MagicMock()
    agent.prusa_agent.tools = [MagicMock()]
    agent.prusa_agent.invoke.side_effect = GraphRecursionError("recursion limit")
    snapshot = MagicMock()
    snapshot.values = {
        "messages": [
            HumanMessage(content="print it"),
            AIMessage(
                content="",
                tool_calls=[{"id": "p", "name": "get_printers", "args": {}}],
            ),
            ToolMessage(content="MK4 idle", tool_call_id="p", name="get_printers"),
        ]
    }
    agent.prusa_agent.agent.get_state.return_value = snapshot

    state = SupervisorState(messages=[HumanMessage(content="print it")], next="")
    result = agent._prusa_node(state)  # must not raise

    assert "get_printers" in [getattr(m, "name", None) for m in result["messages"]]


@pytest.mark.unit
def test_salvage_falls_back_to_the_input_when_the_checkpointer_fails(_mock_agents):
    """Salvage must never raise -- it is the recovery path."""
    from langgraph.errors import GraphRecursionError

    agent = SupervisorAgent()
    agent.prusa_agent = MagicMock()
    agent.prusa_agent.tools = [MagicMock()]
    agent.prusa_agent.invoke.side_effect = GraphRecursionError("recursion limit")
    agent.prusa_agent.agent.get_state.side_effect = RuntimeError("checkpointer gone")

    state = SupervisorState(messages=[HumanMessage(content="print it")], next="")
    result = agent._prusa_node(state)  # must not raise

    assert result["next"] == ""
    # Returning the input verbatim would surface ZERO new messages -- the same
    # blank reply this PR exists to remove, one layer up.
    assert len(result["messages"]) == 1
    assert "stuck in a loop" in result["messages"][0].content


@pytest.mark.unit
def test_a_forced_stop_does_not_read_as_a_productive_delegation(_mock_agents):
    """The idle-loop detector asks "did any tool run" by looking for
    ToolMessages -- and force_end's close-out message means the opposite.

    Counting it would let the supervisor re-route to an agent that had just
    given up. Bounded by the same-agent rerouting cap, but the signal is wrong
    and that cap is the only thing between a stuck agent and re-delegation.
    """
    from src.agents.base_agent import FORCED_STOP_MARKER

    agent = SupervisorAgent()
    state = SupervisorState(messages=[HumanMessage(content="train")], next="")
    result = {
        "messages": [
            HumanMessage(content="train"),
            AIMessage(
                content="",
                tool_calls=[{"id": "s", "name": "submit_slurm_job", "args": {}}],
            ),
            ToolMessage(
                content="Not executed — the agent stopped before this call ran.",
                tool_call_id="s",
                name="submit_slurm_job",
                additional_kwargs={FORCED_STOP_MARKER: True},
            ),
        ]
    }

    agent._extract_agent_result(state, result)

    assert agent._last_delegation_had_tools is False


@pytest.mark.unit
def test_a_real_tool_result_still_reads_as_productive(_mock_agents):
    agent = SupervisorAgent()
    state = SupervisorState(messages=[HumanMessage(content="train")], next="")
    result = {
        "messages": [
            HumanMessage(content="train"),
            AIMessage(
                content="",
                tool_calls=[{"id": "s", "name": "submit_slurm_job", "args": {}}],
            ),
            ToolMessage(
                content="{'status': 'success', 'job_id': '1'}",
                tool_call_id="s",
                name="submit_slurm_job",
            ),
        ]
    }

    agent._extract_agent_result(state, result)

    assert agent._last_delegation_had_tools is True
