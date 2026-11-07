"""Tests for the whiteboard agent.

Written against the ``BaseAgent`` contract -- ``_should_continue`` returns
``"tool_node"``/``"__end__"`` -- and patching
``src.agents.base_agent.init_chat_model``, since this module does not import
that symbol itself (see CLAUDE.md on the patch-target trap). Every agent shares
that contract now; PrusaAgent was the last holdout and no longer is.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.agents.excalidraw_agent import ExcalidrawAgent
from src.agents.supervisor_agent import SupervisorAgent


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
    """The graph comes from BaseAgent rather than being rebuilt here."""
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
# capability blocks
# --------------------------------------------------------------------------


class _SupervisorStub:
    """Just enough supervisor to exercise the prompt helpers.

    Carries the real methods, so this tests the shipped logic rather than a
    reimplementation of it -- only the state they read is stubbed.

    Constructing a real supervisor instead would instantiate every agent, and
    enabling the canvas means SKIP_MCP=false, which also un-disables PrusaAgent
    and sends it at a printer server that only exists on a machine running the
    compose stack. That is exactly how these tests passed locally and failed in
    CI once already.
    """

    _strip_disabled_capabilities = SupervisorAgent._strip_disabled_capabilities
    _canvas_available = SupervisorAgent._canvas_available
    _step_export_available = SupervisorAgent._step_export_available
    _build_routing_prompt = SupervisorAgent._build_routing_prompt
    _supervisor_response_node = SupervisorAgent._supervisor_response_node

    def __init__(self, canvas_agent):
        self.excalidraw_agent = canvas_agent
        self.model_name = "openai:test"
        self.llm = MagicMock()
        self.llm.invoke.return_value = AIMessage(content="here is what I can do")


def _canvas_agent(tools=True):
    """A stand-in canvas agent.

    ``tools`` distinguishes the two ways the whiteboard can be off: the agent
    was never built (None), or it was built against a server that turned out to
    be unreachable and loaded nothing.
    """
    return SimpleNamespace(tools=[MagicMock()] if tools else [])


def _prompts_for(canvas_agent):
    """Both AGENT_CAPABILITIES consumers, for a given canvas-agent state."""
    stub = _SupervisorStub(canvas_agent)
    # The capabilities prompt is read back from what the node actually sent the
    # LLM, not from the helper. Calling the helper directly would pass even if
    # the node never used it -- which is precisely the bug this covers.
    stub._supervisor_response_node({"messages": []})
    sent = stub.llm.invoke.call_args[0][0]
    return stub._build_routing_prompt(), sent[0].content


@pytest.mark.unit
def test_the_capability_block_is_removed_from_both_prompts_when_off():
    """AGENT_CAPABILITIES feeds the router AND the capabilities answer.

    Stripping only the router would fix which agents get *considered* while
    leaving "what can you do?" advertising a whiteboard that is switched off --
    and the follow-up request would then hit the bypass message.

    Removal also keeps disabled runs byte-identical to before this agent
    existed, which is what makes benchmark routing numbers comparable.
    """
    from src.utils.prompts import EXCALIDRAW_CAPABILITY_BLOCK

    routing, capabilities = _prompts_for(None)

    for prompt in (routing, capabilities):
        assert EXCALIDRAW_CAPABILITY_BLOCK not in prompt
        assert "excalidraw_agent" not in prompt
        assert "whiteboard" not in prompt.lower()


@pytest.mark.unit
def test_the_capability_block_is_present_in_both_prompts_when_on():
    from src.utils.prompts import EXCALIDRAW_CAPABILITY_BLOCK

    routing, capabilities = _prompts_for(_canvas_agent())

    assert EXCALIDRAW_CAPABILITY_BLOCK in routing
    assert EXCALIDRAW_CAPABILITY_BLOCK in capabilities


@pytest.mark.unit
def test_the_prompts_follow_the_agent_not_the_environment(monkeypatch):
    """One source of truth.

    config.canvas_enabled reads the environment on every access, while the
    agent is built once in __init__. Keying the prompt on the env would let a
    flag flipped after construction advertise an agent that is None -- or hide
    one that works.
    """
    from src.utils.prompts import EXCALIDRAW_CAPABILITY_BLOCK

    monkeypatch.setenv("SKIP_CANVAS", "true")  # says disabled...
    routing, capabilities = _prompts_for(_canvas_agent())  # ...but the agent exists

    assert EXCALIDRAW_CAPABILITY_BLOCK in routing
    assert EXCALIDRAW_CAPABILITY_BLOCK in capabilities


@pytest.mark.unit
def test_an_agent_with_no_tools_is_not_offered(monkeypatch):
    """Enabled-but-unreachable must not be advertised.

    The agent absorbs a connection failure and comes back tool-less, and every
    downstream check keys on "is there an agent" -- so without this it would be
    listed in the capabilities answer, routed to, and then reply in prose about
    a diagram it never drew.
    """
    from src.agents import supervisor_agent as sup_mod

    monkeypatch.delenv("SKIP_CANVAS", raising=False)
    monkeypatch.delenv("SKIP_MCP", raising=False)

    toolless = MagicMock()
    toolless.tools = []

    with (
        patch.object(sup_mod, "ExcalidrawAgent", return_value=toolless),
        patch.object(sup_mod, "EngineeringAgent"),
        patch.object(sup_mod, "HPCAgent"),
        patch.object(sup_mod, "SearchAgent"),
        patch.object(sup_mod, "RAGAgent"),
        patch.object(sup_mod, "ArXivAgent"),
        patch.object(sup_mod, "PrusaAgent"),
        patch.object(sup_mod, "CLIAgent"),
        patch.object(sup_mod, "init_chat_model"),
        patch.object(sup_mod, "get_checkpointer", return_value=None),
    ):
        supervisor = sup_mod.SupervisorAgent()

    assert supervisor.excalidraw_agent is None


@pytest.mark.unit
def test_an_agent_with_tools_is_offered(monkeypatch):
    from src.agents import supervisor_agent as sup_mod

    monkeypatch.delenv("SKIP_CANVAS", raising=False)
    monkeypatch.delenv("SKIP_MCP", raising=False)

    working = MagicMock()
    working.tools = [MagicMock()]

    with (
        patch.object(sup_mod, "ExcalidrawAgent", return_value=working),
        patch.object(sup_mod, "EngineeringAgent"),
        patch.object(sup_mod, "HPCAgent"),
        patch.object(sup_mod, "SearchAgent"),
        patch.object(sup_mod, "RAGAgent"),
        patch.object(sup_mod, "ArXivAgent"),
        patch.object(sup_mod, "PrusaAgent"),
        patch.object(sup_mod, "CLIAgent"),
        patch.object(sup_mod, "init_chat_model"),
        patch.object(sup_mod, "get_checkpointer", return_value=None),
    ):
        supervisor = sup_mod.SupervisorAgent()

    assert supervisor.excalidraw_agent is working


@pytest.mark.unit
def test_a_toolless_canvas_agent_counts_as_off():
    """The canvas server can die without the agent becoming None.

    _create_tools returns [] when the server is unreachable while
    canvas_enabled is still true, so the agent exists and can draw nothing. A
    tool-less agent does not merely fail -- it answers with an EMPTY message,
    because the model's whole response is a tool call that BaseAgent's guard
    strips. Advertising it would promise a whiteboard that silently does
    nothing.
    """
    from src.utils.prompts import EXCALIDRAW_CAPABILITY_BLOCK

    routing, capabilities = _prompts_for(_canvas_agent(tools=False))

    for prompt in (routing, capabilities):
        assert EXCALIDRAW_CAPABILITY_BLOCK not in prompt
        assert "whiteboard" not in prompt.lower()


@pytest.mark.unit
def test_the_node_bypasses_a_toolless_canvas_agent():
    """The prompt and the node must agree -- both ask _canvas_available."""
    agent = SupervisorAgent.__new__(SupervisorAgent)
    agent.excalidraw_agent = _canvas_agent(tools=False)
    agent._last_delegation_had_tools = False

    result = SupervisorAgent._excalidraw_node(agent, {"messages": []})

    assert "not available" in result["messages"][0].content
    assert agent._last_delegation_had_tools is True
