"""Convergence charts for the optimizations behind an answer.

``optimize_design`` returns its objective values at every step
(``optimization_info``), which the agent sees and the user never did. After a
turn, each successful optimization in it becomes a chart record stored with the
answer, so the chart is drawn again when the conversation is reopened.

A record is JSON: the problem, the steps, and one series per objective. A
multi-objective problem (thermoelastic) gets a chart per objective, side by
side, since its objectives differ by orders of magnitude.
"""

from __future__ import annotations

import ast
import logging
from typing import Any

import streamlit as st
from langchain_core.messages import ToolMessage

logger = logging.getLogger(__name__)

_OPTIMIZE_TOOL = "optimize_design"
# EngiBench's objective names, where they are not words already.
_OBJECTIVE_LABELS = {"c": "Compliance"}
_MIN_STEPS = 2  # a line needs two points
_LOG_SPAN = 100  # max/min above which a series is drawn on a log scale


def _objective_label(name: str) -> str:
    return _OBJECTIVE_LABELS.get(name, name.replace("_", " ").capitalize())


def _objective_names(problem: str, count: int) -> list[str]:
    """The problem's objectives, named for a chart; numbered if they do not fit."""
    try:
        from src.tools.engibench import get_problem_class  # noqa: PLC0415

        names = [name for name, _ in get_problem_class(problem).objectives]  # type: ignore[attr-defined]
    except Exception:
        names = []
    if len(names) != count:
        names = [f"Objective {i + 1}" for i in range(count)]
    return [_objective_label(name) for name in names]


def convergence_chart(result: dict[str, Any]) -> dict[str, Any] | None:
    """The chart record for one ``optimize_design`` result, or None if it has none."""
    steps = result.get("optimization_info")
    if not result.get("success") or not isinstance(steps, list):
        return None
    rows = [
        step
        for step in steps
        if isinstance(step, dict) and isinstance(step.get("obj_values"), list)
    ]
    if len(rows) < _MIN_STEPS:
        return None
    count = min(len(row["obj_values"]) for row in rows)
    if not count:
        return None
    problem = str(result.get("problem_type", ""))
    names = _objective_names(problem, count)
    return {
        "kind": "convergence",
        "problem": problem,
        "steps": [row.get("step", i + 1) for i, row in enumerate(rows)],
        "series": {
            name: [float(row["obj_values"][i]) for row in rows]
            for i, name in enumerate(names)
        },
    }


def convergence_charts(messages: list[Any]) -> list[dict[str, Any]]:
    """Chart records for every successful optimization among a turn's messages."""
    charts = []
    for message in messages:
        if not isinstance(message, ToolMessage) or message.name != _OPTIMIZE_TOOL:
            continue
        try:
            # BaseAgent stores a tool's result as str(result), a Python repr.
            result = ast.literal_eval(str(message.content))
        except (ValueError, SyntaxError):
            logger.debug("Could not read an optimize_design result for its chart")
            continue
        if isinstance(result, dict) and (chart := convergence_chart(result)):
            charts.append(chart)
    return charts


def _objective_chart(steps: list[Any], name: str, values: list[float]) -> Any:
    """One objective against step, on a log scale when it spans decades.

    A run typically starts orders of magnitude above where it settles (a beams2d
    starting design can have a compliance of 10^9, settling near 250), which
    on a linear axis flattens the whole convergence into the floor.
    """
    import altair as alt  # noqa: PLC0415

    positive = all(value > 0 for value in values)
    log = positive and max(values) / min(values) > _LOG_SPAN
    rows = [
        {"Step": step, "Value": value}
        for step, value in zip(steps, values, strict=True)
    ]
    return (
        alt.Chart(alt.Data(values=rows), title=name + (" (log scale)" if log else ""))
        .mark_line()
        .encode(
            x=alt.X("Step:Q"),
            y=alt.Y(
                "Value:Q",
                title=None,
                scale=alt.Scale(type="log") if log else alt.Undefined,
            ),
            tooltip=[
                alt.Tooltip("Step:Q"),
                alt.Tooltip("Value:Q", title=name, format=".4g"),
            ],
        )
    )


def _relative_chart(steps: list[Any], series: dict[str, list[float]]) -> Any:
    """Several objectives in one chart, each as a fraction of its own maximum.

    Thermoelastic's objectives differ by orders of magnitude (compliances in the
    hundreds, a volume-fraction error near zero), so on a shared axis all but
    one would be flat; side by side, at a third of the chat's width each, their
    names do not fit. The tooltip keeps the real values.
    """
    import altair as alt  # noqa: PLC0415

    rows = []
    for name, values in series.items():
        peak = max(abs(value) for value in values) or 1.0
        rows += [
            {"Step": step, "Objective": name, "Relative": value / peak, "Value": value}
            for step, value in zip(steps, values, strict=True)
        ]
    return (
        alt.Chart(alt.Data(values=rows), title="Objectives, relative to their maximum")
        .mark_line()
        .encode(
            x=alt.X("Step:Q"),
            y=alt.Y("Relative:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color(
                "Objective:N", legend=alt.Legend(orient="bottom", title=None)
            ),
            tooltip=[
                alt.Tooltip("Step:Q"),
                alt.Tooltip("Objective:N"),
                alt.Tooltip("Value:Q", format=".4g"),
            ],
        )
    )


def render_charts(charts: list[dict[str, Any]] | None) -> None:
    """Draw an answer's stored charts."""
    for chart in charts or []:
        if chart.get("kind") != "convergence":
            continue
        series = chart["series"]
        st.caption(f"Optimization convergence · {chart['problem']}")
        if len(series) == 1:
            [(name, values)] = series.items()
            spec, height = _objective_chart(chart["steps"], name, values), 260
        else:  # the legend takes room below the plot
            spec, height = _relative_chart(chart["steps"], series), 320
        # The height is the whole element's, title, axes and legend included:
        # Streamlit fits the chart into it. Set on the spec instead, as
        # .properties(height=200), it left the plot a sliver under its legend.
        st.altair_chart(spec, width="stretch", height=height)
