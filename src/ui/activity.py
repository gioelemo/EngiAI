"""The live activity panel shown while an agent run is in progress.

One user turn runs the whole multi-agent graph in a single ``invoke``, which can
take minutes, and used to show nothing but a spinner. ``ActivityTracker`` is a
LangChain callback handler passed in through that run's config. LangGraph hands
the config's callbacks to every node, and a delegated agent's own ``invoke``
picks them up from the run context even though it is given a fresh config, so
tool calls deep inside a sub-agent still arrive here
(``tests/test_agents/test_supervisor_events.py`` pins this). The supervisor
announces each routing decision with a custom event, ``ROUTE_EVENT``.

When the run ends, the panel collapses to a one-line summary, and the steps are
kept with the answer so ``render_activity`` can show them again in the history.
"""

from __future__ import annotations

import time
from typing import Any
from uuid import UUID

import streamlit as st
from langchain_core.callbacks import BaseCallbackHandler
from streamlit.runtime.scriptrunner import get_script_run_ctx

from src.agents.supervisor_agent import ROUTE_EVENT

# RouteDecision.agent -> how the panel names it. FINISH is not listed: it ends
# the run rather than doing anything, so it gets no line.
AGENT_LABELS = {
    "engineering_agent": "Engineering agent",
    "hpc_agent": "HPC agent",
    "search_agent": "Search agent",
    "rag_agent": "RAG agent",
    "arxiv_agent": "ArXiv agent",
    "prusa_agent": "Prusa agent",
    "excalidraw_agent": "Whiteboard agent",
    "cli_agent": "CLI agent",
}

# Routing reasons are one sentence by instruction, but a model can ignore that.
_MAX_REASON_CHARS = 200
_MINUTE = 60

# BaseAgent's clarification tool is a question for the user, not work done, so
# it reads as one and is left out of the tool count.
_CLARIFICATION_TOOL = "ask_human_for_clarification"


def format_duration(seconds: float) -> str:
    """Render a duration the way the panel shows it: "<1 s", "12 s", "2 min 5 s"."""
    if seconds < 1:
        return "<1 s"
    if seconds < _MINUTE:
        return f"{seconds:.0f} s"
    minutes, rest = divmod(round(seconds), _MINUTE)
    return f"{minutes} min {rest} s" if rest else f"{minutes} min"


class ActivityTracker(BaseCallbackHandler):
    """Draws a run's routing decisions and tool calls into an ``st.status``.

    ``status`` may be None, in which case the tracker only records, which is
    what the tests use. Callbacks normally arrive on the script thread, since
    ``BaseAgent._tool_node`` runs tools one after another inline; any that do
    not cannot write to the page, so their lines are buffered and drawn at the
    next chance instead of being dropped.
    """

    def __init__(self, status: Any = None) -> None:
        self._status = status
        self._started = time.monotonic()
        self._steps: list[str] = []
        self._agents: list[str] = []
        self._tool_count = 0
        self._tools: dict[UUID, tuple[str, float, Any]] = {}
        self._pending: list[str] = []

    # -- LangChain callbacks -------------------------------------------------
    # The signatures are BaseCallbackHandler's: mypy requires the supertype's
    # argument names, so the ones these handlers do not need are kept and
    # marked rather than renamed.

    def on_custom_event(self, name: str, data: Any, **_kwargs: Any) -> None:
        """Turn a routing decision into a line such as "Routed to HPC agent"."""
        if name != ROUTE_EVENT or not isinstance(data, dict):
            return
        agent = data.get("agent")
        reason = str(data.get("reasoning") or "").strip()
        if len(reason) > _MAX_REASON_CHARS:
            reason = reason[: _MAX_REASON_CHARS - 1].rstrip() + "…"

        if agent == "supervisor_response":
            line = ":material/chat: Answering directly"
        elif agent in AGENT_LABELS:
            label = AGENT_LABELS[agent]
            if label not in self._agents:
                self._agents.append(label)
            line = f":material/alt_route: Routed to **{label}**"
            # The supervisor's loop guard overrode the router, which had picked
            # the agent that just finished. Saying so explains why the route
            # differs from what the router wanted.
            overridden = AGENT_LABELS.get(str(data.get("redirected_from")))
            if overridden:
                line += f" (redirected: the router picked {overridden} again)"
        else:  # FINISH, or a value the router should not produce
            return
        self._add(f"{line} — {reason}" if reason else line)

    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,  # noqa: ARG002
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Show "Running `tool`…" until the tool reports back."""
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        slot = None
        if self._status is not None and self._on_script_thread():
            self._flush()
            slot = self._status.empty()
            slot.markdown(
                ":material/help: Asking you a question…"
                if name == _CLARIFICATION_TOOL
                else f":material/progress_activity: Running `{name}`…"
            )
        self._tools[run_id] = (name, time.monotonic(), slot)

    def on_tool_end(
        self,
        output: Any,  # noqa: ARG002
        *,
        run_id: UUID,
        **_kwargs: Any,
    ) -> None:
        """Replace the running line with the tool's name and how long it took."""
        self._finish_tool(run_id, ":material/check:", "")

    def on_tool_error(
        self,
        error: BaseException,  # noqa: ARG002
        *,
        run_id: UUID,
        **_kwargs: Any,
    ) -> None:
        """Mark the tool as failed; the agent sees the error and may retry."""
        self._finish_tool(run_id, ":material/error:", " failed")

    # -- run lifecycle -------------------------------------------------------

    def summary(self, *, waiting: bool = False) -> str:
        """One line for the collapsed panel, e.g. "Done in 48 s · HPC agent · 3 tools"."""
        parts = [
            ("Waiting for your confirmation" if waiting else "Done")
            + f" in {format_duration(time.monotonic() - self._started)}"
        ]
        if self._agents:
            parts.append(", ".join(self._agents))
        if self._tool_count:
            parts.append(
                f"{self._tool_count} tool{'s' if self._tool_count > 1 else ''}"
            )
        return " · ".join(parts)

    def finish(self, *, waiting: bool = False) -> dict[str, Any]:
        """Collapse the panel to its summary and return the record to keep.

        ``waiting`` is for a run paused for the user to confirm a command: it
        has not failed, but it has not finished either.
        """
        for run_id in list(self._tools):  # still running when the run stopped
            self._finish_tool(run_id, ":material/pause:", " did not finish")
        self._flush()
        record = self.record(waiting=waiting)
        if self._status is not None:
            self._status.update(
                label=record["summary"], state="complete", expanded=False
            )
        return record

    def fail(self) -> None:
        """Show that the run stopped on an error, keeping the steps visible."""
        self._flush()
        if self._status is not None:
            elapsed = format_duration(time.monotonic() - self._started)
            self._status.update(
                label=f"Stopped by an error after {elapsed}",
                state="error",
                expanded=True,
            )

    def record(self, *, waiting: bool = False) -> dict[str, Any]:
        """What is stored with the answer: its summary line and its steps."""
        return {"summary": self.summary(waiting=waiting), "steps": list(self._steps)}

    # -- internals -----------------------------------------------------------

    def _finish_tool(self, run_id: UUID, icon: str, outcome: str) -> None:
        name, started, slot = self._tools.pop(run_id, ("tool", time.monotonic(), None))
        if name == _CLARIFICATION_TOOL and not outcome:
            line = ":material/help: Asked you a question"
        else:
            self._tool_count += 1
            elapsed = format_duration(time.monotonic() - started)
            line = f"{icon} `{name}`{outcome} · {elapsed}"
        self._steps.append(line)
        if slot is not None and self._on_script_thread():
            slot.markdown(line)
        elif self._status is not None:
            self._pending.append(line)

    def _add(self, line: str) -> None:
        self._steps.append(line)
        if self._status is None:
            return
        if self._on_script_thread():
            self._flush()
            self._status.markdown(line)
        else:
            self._pending.append(line)

    def _flush(self) -> None:
        if self._status is None or not self._pending or not self._on_script_thread():
            return
        for line in self._pending:
            self._status.markdown(line)
        self._pending.clear()

    @staticmethod
    def _on_script_thread() -> bool:
        return get_script_run_ctx(suppress_warning=True) is not None


def render_activity(record: dict[str, Any] | None, message_idx: int) -> None:
    """Show a stored run's steps as a compact expander above its answer."""
    if not record or not record.get("steps"):
        return
    with st.expander(
        record.get("summary") or "Activity",
        icon=":material/manage_search:",
        type="compact",
        key=f"activity_{message_idx}",
    ):
        for step in record["steps"]:
            st.markdown(step)
