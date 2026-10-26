"""A delegated agent's clarification question must end the turn.

Reproduces a real run of "Optimize a 2D beam with 35% volume fraction, then
sketch the resulting design on the whiteboard". The engineering agent asked for
the filter radius and force distance, as its prompt tells it to. Because the
router had planned a second step, the supervisor counted the question as work
done and carried on: the question never reached the user, the loop guard told
the router engineering had "completed its work", and the whiteboard agent drew
an "optimized" design that was never computed.

The agent here is a real BaseAgent graph with the real clarification tool, so
the run goes through `_tool_node` and `clarification_response` as in the app.
Only the models are scripted.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from src.agents.supervisor_agent import RouteDecision, SupervisorAgent
from src.tools.human_input import ask_human_for_clarification
from tests.test_agents.conftest import FakeLLMWithTools, make_cli_agent

_QUESTION = "Which filter radius (rmin) and force distance (forcedist) should I use?"


@tool
def optimize(x: str) -> str:
    """A stand-in design tool."""
    return f"optimized {x}"


def _call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"id": call_id, "name": name, "args": args}]
    )


def _supervisor(
    engineering_responses: list[AIMessage], *decisions: RouteDecision
) -> Any:
    """A supervisor whose engineering slot is a real agent with scripted replies."""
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
    sup.routing_llm.invoke.side_effect = list(decisions)

    worker = make_cli_agent()
    worker.tools = [optimize, ask_human_for_clarification]
    worker.tools_by_name = {t.name: t for t in worker.tools}
    worker.llm_with_tools = FakeLLMWithTools(responses=engineering_responses)
    sup.engineering_agent = worker  # type: ignore[assignment]  # any BaseAgent graph
    return sup


_OPTIMIZE_THEN_SKETCH = (
    RouteDecision(
        agent="engineering_agent", reasoning="optimize first", more_steps_after=True
    ),
    RouteDecision(agent="excalidraw_agent", reasoning="now sketch it"),
)


def _run(sup: Any) -> list[Any]:
    result = sup.invoke(
        {"messages": [HumanMessage(content="Optimize a 2D beam, then sketch it")]},
        {"configurable": {"thread_id": "clarify"}},
    )
    return result["messages"]


@pytest.mark.unit
def test_a_question_ends_the_turn_even_with_more_steps_planned() -> None:
    """The user sees the question; the planned whiteboard step does not run."""
    sup = _supervisor(
        [
            _call(
                ask_human_for_clarification.name,
                {"clarification_request": _QUESTION},
                "c1",
            )
        ],
        *_OPTIMIZE_THEN_SKETCH,
    )

    messages = _run(sup)

    assert messages[-1].content == _QUESTION, "the question is not the turn's answer"
    assert sup.routing_llm.invoke.call_count == 1, (
        "the supervisor routed again after the agent asked the user"
    )


@pytest.mark.unit
def test_a_question_after_real_work_still_ends_the_turn() -> None:
    """Tools that ran first do not license carrying on past the question.

    This is the case the flag exists for: excluding the clarification from the
    tool count alone would still see a productive delegation and loop back.
    """
    sup = _supervisor(
        [
            _call(optimize.name, {"x": "beam"}, "o1"),
            _call(
                ask_human_for_clarification.name,
                {"clarification_request": _QUESTION},
                "c1",
            ),
        ],
        *_OPTIMIZE_THEN_SKETCH,
    )

    messages = _run(sup)

    assert messages[-1].content == _QUESTION
    assert sup.routing_llm.invoke.call_count == 1


@pytest.mark.unit
def test_a_productive_step_still_hands_back_for_the_next_one() -> None:
    """Without a question, a planned second step still runs: no regression."""
    sup = _supervisor(
        [_call(optimize.name, {"x": "beam"}, "o1"), AIMessage(content="Optimized.")],
        RouteDecision(
            agent="engineering_agent", reasoning="optimize first", more_steps_after=True
        ),
        RouteDecision(agent="FINISH", reasoning="done", final_response="All done."),
    )

    _run(sup)

    assert sup.routing_llm.invoke.call_count == 2, "the next step was skipped"
