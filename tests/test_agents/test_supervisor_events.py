"""Events a supervisor run reports to its callbacks.

The chat's activity panel is a callback handler passed in the top-level config,
so it depends on two things checked here: the supervisor announces each routing
decision, and a tool called *inside a delegated agent* still reaches the handler.
The second is not obvious -- every delegation invokes its agent with a fresh
config naming its own thread -- and nothing else in the suite would notice if it
stopped holding, because the other supervisor tests replace every agent with a
mock.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from src.agents.supervisor_agent import ROUTE_EVENT, RouteDecision, SupervisorAgent
from tests.test_agents.conftest import FakeLLMWithTools, make_cli_agent


class _Recorder(BaseCallbackHandler):
    """Keeps every route announcement and tool start/end it is given."""

    def __init__(self) -> None:
        self.routes: list[dict[str, Any]] = []
        self.started: list[str] = []
        self.ended: list[str] = []
        self._names: dict[UUID, str] = {}

    def on_custom_event(
        self, name: str, data: Any, *, run_id: UUID, **kwargs: Any
    ) -> None:
        if name == ROUTE_EVENT:
            self.routes.append(data)

    def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._names[run_id] = serialized["name"]
        self.started.append(serialized["name"])

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self.ended.append(self._names[run_id])


@tool
def probe(x: str) -> str:
    """A stand-in tool for the delegated agent to call."""
    return f"probed {x}"


@tool
def lookup(x: str) -> str:
    """A second stand-in tool, for a second agent."""
    return f"looked up {x}"


def _worker(tool_fn: Any, answer: str) -> Any:
    """A real BaseAgent graph that calls ``tool_fn`` once, then answers.

    A CLIAgent with a scripted model, so a delegation runs `_llm_call` and
    `_tool_node` for real, exactly as in the app. Which agent class it is does
    not matter to the supervisor.
    """
    worker = make_cli_agent()
    worker.tools = [tool_fn]
    worker.tools_by_name = {tool_fn.name: tool_fn}
    worker.llm_with_tools = FakeLLMWithTools(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "tc1", "name": tool_fn.name, "args": {"x": "beam"}}],
            ),
            AIMessage(content=answer),
        ]
    )
    return worker


@pytest.fixture
def supervisor() -> SupervisorAgent:
    """A supervisor whose engineering slot holds a real agent graph.

    The router is mocked to delegate to engineering once and stop; tests that
    need another sequence set ``routing_llm.invoke.side_effect``.
    """
    with (
        patch("src.agents.supervisor_agent.EngineeringAgent"),
        patch("src.agents.supervisor_agent.HPCAgent"),
        patch("src.agents.supervisor_agent.SearchAgent"),
        patch("src.agents.supervisor_agent.RAGAgent"),
        patch("src.agents.supervisor_agent.ArXivAgent"),
        patch("src.agents.supervisor_agent.PrusaAgent"),
        patch("src.agents.supervisor_agent.ExcalidrawAgent"),
        patch("src.agents.supervisor_agent.CLIAgent"),
        patch("src.agents.supervisor_agent.init_chat_model") as mock_init,
        patch("src.agents.supervisor_agent.get_checkpointer", return_value=None),
    ):
        mock_init.return_value = MagicMock()
        sup = SupervisorAgent()

    sup.routing_llm = MagicMock()
    sup.routing_llm.invoke.return_value = RouteDecision(
        agent="engineering_agent", reasoning="needs a topology optimization"
    )

    sup.engineering_agent = _worker(probe, "Optimized.")
    return sup


@pytest.mark.unit
def test_run_reports_route_and_nested_tool_calls(supervisor: SupervisorAgent) -> None:
    """The handler sees the routing decision and the delegated agent's tool call."""
    recorder = _Recorder()

    supervisor.invoke(
        {"messages": [HumanMessage(content="optimize a beam")]},
        {"configurable": {"thread_id": "events"}, "callbacks": [recorder]},
    )

    assert recorder.routes == [
        {"agent": "engineering_agent", "reasoning": "needs a topology optimization"}
    ]
    assert recorder.started == ["probe"], (
        "the tool inside the delegated agent never reached the top-level callbacks"
    )
    assert recorder.ended == ["probe"]


@pytest.mark.unit
def test_an_overridden_decision_is_not_announced(supervisor: SupervisorAgent) -> None:
    """Only decisions that run reach the panel, and a redirect says so.

    The router delegates to engineering, then picks engineering again; the loop
    guard overrides that and re-asks, and the router picks search. Announcing
    the overridden pick made the panel show engineering running twice when it
    ran once.
    """
    supervisor.search_agent = _worker(lookup, "Found it.")
    supervisor.routing_llm.invoke.side_effect = [
        RouteDecision(
            agent="engineering_agent", reasoning="optimize", more_steps_after=True
        ),
        RouteDecision(agent="engineering_agent", reasoning="optimize again"),
        RouteDecision(agent="search_agent", reasoning="look it up"),
    ]
    recorder = _Recorder()

    supervisor.invoke(
        {"messages": [HumanMessage(content="optimize, then look it up")]},
        {"configurable": {"thread_id": "redirect"}, "callbacks": [recorder]},
    )

    assert recorder.routes == [
        {"agent": "engineering_agent", "reasoning": "optimize"},
        {
            "agent": "search_agent",
            "reasoning": "look it up",
            "redirected_from": "engineering_agent",
        },
    ]
    assert recorder.started == ["probe", "lookup"]


@pytest.mark.unit
def test_routing_outside_a_run_does_not_raise(supervisor: SupervisorAgent) -> None:
    """Announcing needs a parent run; called bare, the routing step must still work.

    `dispatch_custom_event` raises when there is no run to attach to, which is
    the case whenever a test or a script calls the supervisor node directly.
    """
    update = supervisor._supervisor_node(
        {"messages": [HumanMessage(content="hi")], "next": ""}
    )

    assert update["next"] == "engineering_agent"
