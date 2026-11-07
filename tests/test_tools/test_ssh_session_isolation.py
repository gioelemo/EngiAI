"""Whose SSH login an HPC tool uses, when several browser sessions share the app.

Streamlit serves every session from one process, each script run on its own
thread. The session whose typed password applies used to be a module global,
so the session that ran last decided it for everyone: on a shared lab machine
one person's job could be submitted under another's Euler account. It is now a
ContextVar, bound per script run.

The threads below stand in for two sessions' script runs. Each binds its own
session and stores its own login, then waits for the other before reading, so
under a global both would read whichever bound last.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from src.tools.hpc import (
    _session_credentials_store,
    create_hpc_connection,
    get_ssh_credentials,
    set_current_session_id,
    set_ssh_credentials,
)
from tests.test_agents.conftest import FakeLLMWithTools, make_cli_agent


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv("HPC_BROKER_URL", raising=False)
    _session_credentials_store.clear()
    set_current_session_id(None)
    yield
    _session_credentials_store.clear()
    set_current_session_id(None)


def _login(user: str) -> None:
    set_ssh_credentials(
        host="euler.ethz.ch", user=user, password=f"{user}-pw", session_id=user
    )


def _user() -> str:
    """Whose login an HPC tool would use now, with no session passed."""
    creds = get_ssh_credentials()
    return creds["user"] if creds else "nobody"


def _as_sessions(users: list[str], read: Callable[[str], Any]) -> dict[str, Any]:
    """Run ``read(user)`` per user, each in a thread bound to that user's session."""
    both_bound = threading.Barrier(len(users))
    seen: dict[str, Any] = {}

    def run(user: str) -> None:
        set_current_session_id(user)
        _login(user)
        both_bound.wait(timeout=10)
        try:
            seen[user] = read(user)
        except Exception as exc:  # reported by the assertion
            seen[user] = exc

    threads = [threading.Thread(target=run, args=(u,)) for u in users]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    return seen


@pytest.mark.unit
def test_each_session_reads_its_own_login() -> None:
    seen = _as_sessions(["alice", "bob"], lambda _: _user())

    assert seen == {"alice": "alice", "bob": "bob"}


@pytest.mark.unit
def test_a_tool_inside_an_agent_uses_its_own_sessions_login() -> None:
    """The real agent graph runs tools in LangGraph's workers; the session must follow.

    LangGraph's executors copy the calling context, which is what carries the
    binding from the script run into the tool. Nothing else would notice if a
    LangGraph change stopped that: without it every tool reads no session and
    quietly falls back to the shared SSH key.
    """

    @tool
    def whoami() -> str:
        """Report whose login an HPC tool would use."""
        return _user()

    def make_agent() -> Any:
        agent = make_cli_agent()
        agent.tools = [whoami]
        agent.tools_by_name = {"whoami": whoami}
        agent.llm_with_tools = FakeLLMWithTools(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"id": "tc1", "name": "whoami", "args": {}}],
                ),
                AIMessage(content="done"),
            ]
        )
        return agent

    # Built here, not in the threads: make_cli_agent patches a module attribute,
    # and two threads patching it at once can leave it patched for good.
    agents = {user: make_agent() for user in ("alice", "bob")}

    def run_agent(user: str) -> str:
        state = agents[user].invoke(
            {"messages": [HumanMessage(content="who am I on Euler?")]},
            {"configurable": {"thread_id": user}},
        )
        (reply,) = [m for m in state["messages"] if m.type == "tool"]
        return reply.content

    assert _as_sessions(["alice", "bob"], run_agent) == {"alice": "alice", "bob": "bob"}


@pytest.mark.unit
def test_an_unbound_run_falls_back_to_ssh_config_unless_told_the_session() -> None:
    """A fragment rerun binds nothing, so the job monitor passes the session itself."""
    _login("alice")
    set_current_session_id("alice")
    made: dict[str, Any] = {}

    def fragment_run() -> None:
        made["unbound"] = create_hpc_connection("euler")
        made["explicit"] = create_hpc_connection("euler", session_id="alice")

    with patch("src.tools.hpc.HPCConnection", side_effect=lambda **kw: kw):
        t = threading.Thread(target=fragment_run)
        t.start()
        t.join(timeout=10)

    assert "user" not in made["unbound"], "an unbound run must not borrow a login"
    assert made["unbound"]["host_alias"] == "euler"
    assert made["explicit"]["user"] == "alice"
    assert made["explicit"]["password"] == "alice-pw"


@pytest.mark.unit
def test_an_explicit_session_wins_over_the_bound_one() -> None:
    _login("alice")
    _login("bob")
    set_current_session_id("bob")

    with patch("src.tools.hpc.HPCConnection") as connection:
        create_hpc_connection("euler", session_id="alice")

    assert connection.call_args.kwargs["user"] == "alice"
