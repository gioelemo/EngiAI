"""The CAD agent in the supervisor: routed to by name, scoped to its conversation."""

from __future__ import annotations

import typing
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

pytest.importorskip("build123d")

from src.agents.cad_agent import CADAgent
from src.agents.supervisor_agent import (
    RouteDecision,
    SupervisorAgent,
    route_decision_model,
)
from src.cad.store import PartStore
from src.cad.templates import template_spec
from src.ui.database import DatabaseManager
from tests.test_agents.conftest import FakeLLMWithTools, patched_agents

pytestmark = pytest.mark.unit


def _call(name: str, call_id: str, **args) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"id": call_id, "name": name, "args": args}]
    )


def _agent(responses: list[AIMessage], store: PartStore) -> CADAgent:
    with patch(
        "src.agents.base_agent.init_chat_model",
        return_value=FakeLLMWithTools(responses=responses),
    ):
        return CADAgent(store=store)


@pytest.fixture
def store():
    return PartStore(DatabaseManager(database_url="sqlite:///:memory:"))


@pytest.fixture(autouse=True)
def _chat_app(monkeypatch, tmp_path):
    """The chat app's environment; part files go under a temporary folder."""
    monkeypatch.setenv("EVAL_MODE", "false")
    monkeypatch.delenv("SKIP_CAD_TOOLS", raising=False)
    monkeypatch.chdir(tmp_path)


# --- The routing schema -----------------------------------------------------------------------


def test_the_benchmarks_schema_is_routedecision_itself():
    assert route_decision_model(cad=False) is RouteDecision


def test_the_chat_schema_only_adds_cad_agent_before_cli_agent():
    variant = route_decision_model(cad=True)
    agents = typing.get_args(variant.model_fields["agent"].annotation)
    original = typing.get_args(RouteDecision.model_fields["agent"].annotation)

    assert variant.__name__ == "RouteDecision"
    assert variant.__doc__ == RouteDecision.__doc__
    assert list(variant.model_fields) == list(RouteDecision.model_fields)
    assert [a for a in agents if a != "cad_agent"] == list(original)
    assert agents.index("cad_agent") == agents.index("cli_agent") - 1
    assert isinstance(variant(agent="cad_agent", reasoning="a part"), RouteDecision)


# --- The agent --------------------------------------------------------------------------------


def test_the_agent_fixes_a_spec_the_builder_refused(store):
    bad = {**template_spec("plate"), "features": [{"id": "plate", "type": "box"}]}
    agent = _agent(
        [
            _call("create_cad_part", "1", summary="a plate", spec=bad),
            _call("create_cad_part", "2", summary="a plate", template="plate"),
            AIMessage(content="I made a 100 x 60 x 5 mm plate."),
        ],
        store,
    )
    agent.conversation_id = "chat-1"

    result = agent.invoke(
        {"messages": [HumanMessage(content="a plate")]},
        {"configurable": {"thread_id": "cad-test"}},
    )

    tool_results = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert ['"success": false' in m.content for m in tool_results] == [True, False]
    assert [e.kind for e in store.events(conversation_id="chat-1")] == [
        "build_failed",
        "create",
    ]
    assert result["messages"][-1].content == "I made a 100 x 60 x 5 mm plate."


# --- In the supervisor -------------------------------------------------------------------------


def _supervisor(cad: CADAgent | None) -> SupervisorAgent:
    with (
        patch("src.cad.cad_modeling_available", return_value=cad is not None),
        patched_agents(**({"CADAgent": cad} if cad else {})),
    ):
        return SupervisorAgent()


def test_the_supervisor_routes_with_the_chat_schema_and_scopes_the_conversation(store):
    agent = _agent(
        [
            _call("create_cad_part", "1", summary="a flange", template="flange"),
            AIMessage(content="Here is a flange."),
        ],
        store,
    )
    supervisor = _supervisor(agent)
    bound = supervisor.llm.with_structured_output.call_args.args[0]  # type: ignore[attr-defined]
    supervisor.routing_llm = MagicMock()
    supervisor.routing_llm.invoke.return_value = bound(
        agent="cad_agent", reasoning="the user wants a part"
    )

    supervisor.invoke(
        {"messages": [HumanMessage(content="design a flange")]},
        {"configurable": {"thread_id": "conversation-42"}},
    )

    assert supervisor.cad_agent is agent
    assert "cad_agent" in bound.model_json_schema()["properties"]["agent"]["enum"]
    [part] = store.parts("conversation-42")
    assert part.name == "Flange"


def test_without_the_agent_the_node_says_so_instead_of_routing():
    supervisor = _supervisor(None)

    result = supervisor._cad_node({"messages": [], "next": ""})

    assert supervisor.cad_agent is None
    assert "not available" in result["messages"][0].content


@pytest.mark.parametrize(
    ("stored", "mode"),
    [
        (None, "apply"),
        ("propose", "propose"),
        ("apply", "apply"),
        ("sometimes", "apply"),
    ],
)
def test_the_agent_follows_the_users_edit_mode_setting(store, stored, mode):
    agent = _agent([AIMessage(content="ok")], store)
    if stored is not None:
        store.db.set_setting("cad_edit_mode", stored)

    assert agent.edit_mode == mode
