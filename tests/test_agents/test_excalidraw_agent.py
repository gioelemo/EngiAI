"""Tests for the whiteboard agent.

Written against the ``BaseAgent`` contract -- ``_should_continue`` returns
``"tool_node"``/``"__end__"``, not PrusaAgent's ``"tools"``/``"end"`` -- and
patching ``src.agents.base_agent.init_chat_model``, since this module does not
import that symbol itself (see CLAUDE.md on the patch-target trap).
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.agents.excalidraw_agent import ExcalidrawAgent


@pytest.fixture(autouse=True)
def _fake_llm():
    """Every agent construction here gets a stub LLM."""
    with patch("src.agents.base_agent.init_chat_model") as init:
        llm = MagicMock()
        llm.bind_tools.return_value = llm
        init.return_value = llm
        yield llm


def _agent(**kwargs):
    return ExcalidrawAgent(skip_canvas=True, **kwargs)


# --------------------------------------------------------------------------
# construction and degradation
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_it_builds_with_the_canvas_disabled():
    agent = _agent()
    assert agent.tools == []
    assert agent.mcp_client is None


@pytest.mark.unit
@pytest.mark.parametrize("flag", ["SKIP_CANVAS", "SKIP_MCP"])
def test_either_skip_flag_disables_the_client(monkeypatch, flag):
    """SKIP_MCP is honoured as a master switch on purpose.

    The eval harness, both CI workflows and the autouse test fixture already
    set it, so honouring it means none of them needs touching -- and none of
    them wants an agent reaching for a canvas server that is not running.
    """
    monkeypatch.delenv("SKIP_CANVAS", raising=False)
    monkeypatch.delenv("SKIP_MCP", raising=False)
    monkeypatch.setenv(flag, "true")

    assert ExcalidrawAgent().mcp_client is None


@pytest.mark.unit
def test_an_unreachable_server_leaves_the_agent_toolless_not_broken(monkeypatch):
    """Constructing must not raise.

    SupervisorAgent builds every agent inside its own __init__, so an exception
    here surfaces to the user as "the assistant failed to start" rather than
    "the whiteboard is unavailable".
    """
    monkeypatch.delenv("SKIP_CANVAS", raising=False)
    monkeypatch.delenv("SKIP_MCP", raising=False)

    with patch(
        "src.agents.excalidraw_agent.load_mcp_tools",
        side_effect=ConnectionRefusedError("nothing listening"),
    ):
        agent = ExcalidrawAgent()

    assert agent.tools == []


@pytest.mark.unit
def test_the_client_is_pointed_at_the_configured_url(monkeypatch):
    monkeypatch.delenv("SKIP_CANVAS", raising=False)
    monkeypatch.delenv("SKIP_MCP", raising=False)
    monkeypatch.setenv("CANVAS_MCP_URL", "http://canvas.internal:9999")

    with patch("src.agents.excalidraw_agent.load_mcp_tools", return_value=[]):
        agent = ExcalidrawAgent()

    assert agent.mcp_client is not None
    assert agent.mcp_client.server_url == "http://canvas.internal:9999"


# --------------------------------------------------------------------------
# hidden arguments -- the whole point of the agent layer
# --------------------------------------------------------------------------


def _load_with_captured_hidden_args(monkeypatch):
    """Build an enabled agent and return the hidden_args callable it passed."""
    monkeypatch.delenv("SKIP_CANVAS", raising=False)
    monkeypatch.delenv("SKIP_MCP", raising=False)
    captured = {}

    def fake_load(client, *, hidden_args=None):  # noqa: ARG001
        captured["fn"] = hidden_args
        return []

    with patch("src.agents.excalidraw_agent.load_mcp_tools", side_effect=fake_load):
        agent = ExcalidrawAgent()
    return agent, captured["fn"]


@pytest.mark.unit
def test_canvas_id_and_source_are_hidden_from_the_model(monkeypatch):
    _, hidden_args = _load_with_captured_hidden_args(monkeypatch)
    assert set(hidden_args()) == {"canvas_id", "source"}


@pytest.mark.unit
def test_the_canvas_id_is_late_bound(monkeypatch):
    """The supervisor sets it per turn; the tools are built once.

    Without late binding a chat switch would keep writing to whichever
    conversation happened to be active when the agent was constructed.
    """
    agent, hidden_args = _load_with_captured_hidden_args(monkeypatch)

    agent.canvas_id = "chat-1"
    assert hidden_args()["canvas_id"] == "chat-1"

    agent.canvas_id = "chat-2"
    assert hidden_args()["canvas_id"] == "chat-2"


@pytest.mark.unit
def test_an_unset_canvas_id_falls_back_rather_than_sending_none(monkeypatch):
    agent, hidden_args = _load_with_captured_hidden_args(monkeypatch)
    agent.canvas_id = None
    assert hidden_args()["canvas_id"] == "default"


@pytest.mark.unit
def test_source_is_always_agent(monkeypatch):
    """The server stamps synced_from_ui_at when source is "user".

    Only the UI may claim that; an agent claiming it would make get_canvas
    report a sync that never happened.
    """
    _, hidden_args = _load_with_captured_hidden_args(monkeypatch)
    assert hidden_args()["source"] == "agent"


# --------------------------------------------------------------------------
# graph contract
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_it_uses_the_base_agent_graph():
    """Unlike PrusaAgent, which reimplements it with different node names."""
    assert set(_agent().agent.get_graph().nodes) >= {"llm_call", "tool_node"}


@pytest.mark.unit
def test_should_continue_ends_when_there_are_no_tool_calls():
    agent = _agent()
    state = {"messages": [AIMessage(content="drew it")], "llm_calls": 1}
    assert agent._should_continue(state) == "__end__"


@pytest.mark.unit
def test_should_continue_ends_on_hallucinated_tool_calls_with_no_tools():
    """Gemini emits tool calls even against bind_tools([]).

    Routing to tool_node would produce KeyError ToolMessages in a loop.
    """
    agent = _agent()
    msg = AIMessage(
        content="", tool_calls=[{"name": "draw_elements", "args": {}, "id": "1"}]
    )
    assert agent._should_continue({"messages": [msg], "llm_calls": 1}) == "__end__"


@pytest.mark.unit
def test_the_system_prompt_is_the_whiteboard_one():
    from src.utils.prompts import EXCALIDRAW_AGENT_SYSTEM_PROMPT

    assert _agent()._get_system_prompt() == EXCALIDRAW_AGENT_SYSTEM_PROMPT


@pytest.mark.unit
def test_the_prompt_names_every_tool_the_server_exposes():
    """A tool the prompt never mentions is one the model will not reach for."""
    from src.utils.prompts import EXCALIDRAW_AGENT_SYSTEM_PROMPT

    for name in (
        "read_me",
        "draw_elements",
        "get_canvas",
        "delete_elements",
        "clear_canvas",
    ):
        assert name in EXCALIDRAW_AGENT_SYSTEM_PROMPT, (
            f"{name} missing from the agent prompt"
        )


@pytest.mark.unit
def test_llm_call_prepends_the_system_prompt(_fake_llm):
    agent = _agent()
    _fake_llm.invoke.return_value = AIMessage(content="ok")

    agent._llm_call({"messages": [HumanMessage(content="draw a beam")], "llm_calls": 0})

    sent = _fake_llm.invoke.call_args[0][0]
    assert "whiteboard" in sent[0].content.lower()


# --------------------------------------------------------------------------
# routing prompt
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_the_capability_block_is_removed_when_the_canvas_is_off(monkeypatch):
    """Disabled runs must see the routing prompt they saw before this agent.

    AGENT_CAPABILITIES feeds the router AND SUPERVISOR_CAPABILITIES_PROMPT, so
    it is on the hot path of every benchmark run. Evals set SKIP_MCP=true and
    cannot use the agent, so the block is REMOVED for them rather than left in
    with a "do not route here" paragraph appended -- which would have added
    context to every eval instead of taking it away.
    """
    from src.agents.supervisor_agent import SupervisorAgent
    from src.utils.prompts import EXCALIDRAW_CAPABILITY_BLOCK

    monkeypatch.setenv("SKIP_MCP", "true")

    # Called unbound rather than on a constructed supervisor. Building one
    # instantiates every agent, and enabling the canvas means SKIP_MCP=false,
    # which also un-disables PrusaAgent -- so the test would reach for a printer
    # server that only exists on a machine running the compose stack. This
    # method reads only module state and config, so it needs no instance.
    prompt = SupervisorAgent._build_routing_prompt(None)  # type: ignore[arg-type]

    assert EXCALIDRAW_CAPABILITY_BLOCK not in prompt
    assert "excalidraw_agent" not in prompt


@pytest.mark.unit
def test_the_capability_block_is_present_when_the_canvas_is_on(monkeypatch):
    from src.agents.supervisor_agent import SupervisorAgent
    from src.utils.prompts import EXCALIDRAW_CAPABILITY_BLOCK

    monkeypatch.setenv("SKIP_MCP", "false")
    monkeypatch.setenv("SKIP_CANVAS", "false")

    prompt = SupervisorAgent._build_routing_prompt(None)  # type: ignore[arg-type]

    assert EXCALIDRAW_CAPABILITY_BLOCK in prompt
