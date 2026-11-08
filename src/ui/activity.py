"""The live activity panel shown while an agent run is in progress.

One user turn runs the whole multi-agent graph in a single ``invoke``, which can
take minutes, and used to show nothing but a spinner. ``ActivityTracker`` is a
LangChain callback handler passed in through that run's config. LangGraph hands
the config's callbacks to every node, and a delegated agent's own ``invoke``
picks them up from the run context even though it is given a fresh config, so
tool calls deep inside a sub-agent still arrive here
(``tests/test_agents/test_supervisor_events.py`` pins this). The supervisor
announces each routing decision with a custom event, ``ROUTE_EVENT``.

Each step is drawn as an ``st.expander(type="step")``, so consecutive steps form
a connected timeline: a short label (the agent routed to, the tool and how long
it took) with the detail inside (the router's reason, the outcome). When the
run ends, the panel collapses to a one-line summary, and the steps are kept with
the answer so ``render_activity`` can show them again in the history.
"""

from __future__ import annotations

import ast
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
    "cad_agent": "CAD agent",
    "cli_agent": "CLI agent",
}

# Routing reasons are one sentence by instruction, but a model can ignore that.
# The reason sits inside its step now, not in the label, so it can run longer.
_MAX_REASON_CHARS = 600
_MAX_ERROR_CHARS = 300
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


# One timeline step, as stored with the answer (JSON-safe): an icon, a short
# label, and the detail shown when the step is opened. Streamlit ends a
# timeline at a step with no content, so the detail is never empty. Answers
# saved before the timeline stored plain markdown lines; render_activity still
# shows those.
Step = dict[str, str]


def _step(icon: str, label: str, detail: str) -> Step:
    return {"icon": icon, "label": label, "detail": detail.strip() or "—"}


def _draw_step(container: Any, step: Step) -> None:
    """Draw ``step`` into ``container`` as one step of a timeline."""
    exp = container.expander(step["label"], icon=step["icon"], type="step")
    exp.markdown(step["detail"])


def _clipped(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _clarification_question(inputs: Any, input_str: str) -> str:
    """The question a clarification call asks, from the tool's input.

    The only tool input the panel shows: it is the question the user is about
    to be asked anyway. Other inputs can carry whole scripts or commands.
    """
    if not isinstance(inputs, dict):
        try:
            inputs = ast.literal_eval(input_str)
        except (ValueError, SyntaxError):
            return ""
    if isinstance(inputs, dict):
        return str(inputs.get("clarification_request") or "")
    return ""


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
        self._steps: list[Step] = []
        self._agents: list[str] = []
        self._tool_count = 0
        # run_id -> (tool name, start time, slot holding its step, question)
        self._tools: dict[UUID, tuple[str, float, Any, str]] = {}
        self._pending: list[Step] = []

    # -- LangChain callbacks -------------------------------------------------
    # The signatures are BaseCallbackHandler's: mypy requires the supertype's
    # argument names, so the ones these handlers do not need are kept and
    # marked rather than renamed.

    def on_custom_event(self, name: str, data: Any, **_kwargs: Any) -> None:
        """Turn a routing decision into a step such as "Routed to HPC agent"."""
        if name != ROUTE_EVENT or not isinstance(data, dict):
            return
        agent = data.get("agent")
        reason = _clipped(str(data.get("reasoning") or ""), _MAX_REASON_CHARS)

        if agent == "supervisor_response":
            step = _step(":material/chat:", "Answering directly", reason)
        elif agent in AGENT_LABELS:
            label = AGENT_LABELS[agent]
            if label not in self._agents:
                self._agents.append(label)
            title = f"Routed to **{label}**"
            # The supervisor's loop guard overrode the router, which had picked
            # the agent that just finished. Saying so explains why the route
            # differs from what the router wanted.
            overridden = AGENT_LABELS.get(str(data.get("redirected_from")))
            if overridden:
                title += " (redirected)"
                reason = (
                    f"The router picked {overridden} again, which had just "
                    f"finished, so the supervisor asked it again. {reason}"
                )
            step = _step(":material/alt_route:", title, reason)
        else:  # FINISH, or a value the router should not produce
            return
        self._add(step)

    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Show a "Running `tool`…" step until the tool reports back."""
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        question = (
            _clarification_question(kwargs.get("inputs"), input_str)
            if name == _CLARIFICATION_TOOL
            else ""
        )
        slot = None
        if self._status is not None and self._on_script_thread():
            self._flush()
            # The slot becomes the step, so it does not split the timeline.
            slot = self._status.empty()
            running = (
                _step(":material/help:", "Asking you a question…", question)
                if name == _CLARIFICATION_TOOL
                else _step(
                    ":material/progress_activity:", f"Running `{name}`…", "Running…"
                )
            )
            _draw_step(slot, running)
        self._tools[run_id] = (name, time.monotonic(), slot, question)

    def on_tool_end(
        self,
        output: Any,  # noqa: ARG002
        *,
        run_id: UUID,
        **_kwargs: Any,
    ) -> None:
        """Replace the running step with the tool's name and how long it took."""
        self._finish_tool(run_id, "done")

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **_kwargs: Any,
    ) -> None:
        """Mark the tool as failed; the agent sees the error and may retry."""
        self._finish_tool(run_id, "failed", error)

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
            self._finish_tool(run_id, "unfinished")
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
        """What is stored with the answer: its summary line, steps and agents."""
        return {
            "summary": self.summary(waiting=waiting),
            "steps": list(self._steps),
            "agents": list(self._agents),
        }

    # -- internals -----------------------------------------------------------

    def _finish_tool(
        self, run_id: UUID, outcome: str, error: BaseException | None = None
    ) -> None:
        name, started, slot, question = self._tools.pop(
            run_id, ("tool", time.monotonic(), None, "")
        )
        elapsed = format_duration(time.monotonic() - started)
        if name == _CLARIFICATION_TOOL and outcome == "done":
            step = _step(
                ":material/help:",
                "Asked you a question",
                question or "The agent asked for more details.",
            )
        else:
            self._tool_count += 1
            if outcome == "done":
                step = _step(":material/check:", f"`{name}` · {elapsed}", "Completed.")
            elif outcome == "failed":
                step = _step(
                    ":material/error:",
                    f"`{name}` failed · {elapsed}",
                    _clipped(f"{type(error).__name__}: {error}", _MAX_ERROR_CHARS),
                )
            else:
                step = _step(
                    ":material/pause:",
                    f"`{name}` did not finish · {elapsed}",
                    "The run stopped before this tool reported back.",
                )
        self._steps.append(step)
        if slot is not None and self._on_script_thread():
            _draw_step(slot, step)
        elif self._status is not None:
            self._pending.append(step)

    def _add(self, step: Step) -> None:
        self._steps.append(step)
        if self._status is None:
            return
        if self._on_script_thread():
            self._flush()
            _draw_step(self._status, step)
        else:
            self._pending.append(step)

    def _flush(self) -> None:
        if self._status is None or not self._pending or not self._on_script_thread():
            return
        for step in self._pending:
            _draw_step(self._status, step)
        self._pending.clear()

    @staticmethod
    def _on_script_thread() -> bool:
        return get_script_run_ctx(suppress_warning=True) is not None


def render_activity(record: dict[str, Any] | None, message_idx: int) -> None:
    """Show a stored run's steps as a timeline, in a compact expander above its answer."""
    if not record or not record.get("steps"):
        return
    with st.expander(
        record.get("summary") or "Activity",
        icon=":material/manage_search:",
        type="compact",
        key=f"activity_{message_idx}",
    ):
        for step in record["steps"]:
            if isinstance(step, dict):
                _draw_step(st, step)
            else:  # saved before the timeline: one markdown line per step
                st.markdown(step)
