"""Convergence charts: built from a turn's optimize_design results, drawn under the answer."""

from __future__ import annotations

import contextlib
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from src.ui.charts import (
    _objective_chart,
    _relative_chart,
    convergence_chart,
    convergence_charts,
)

with contextlib.suppress(ImportError):
    from streamlit.testing.v1 import AppTest


def _result(problem: str, *steps: list[float], success: bool = True) -> dict[str, Any]:
    """An optimize_design result, as _format_optimization_result shapes it."""
    return {
        "success": success,
        "problem_type": problem,
        "optimization_info": [
            {"obj_values": values, "step": i + 1, "obj_values_update": None}
            for i, values in enumerate(steps)
        ],
    }


def _tool(result: dict[str, Any], name: str = "optimize_design") -> ToolMessage:
    # BaseAgent's tool node stores str(result): a Python repr, not JSON.
    return ToolMessage(content=str(result), tool_call_id="c1", name=name)


@pytest.mark.unit
def test_a_single_objective_run_becomes_one_named_series():
    chart = convergence_chart(_result("beams2d", [1879.4], [612.0], [245.1]))

    assert chart == {
        "kind": "convergence",
        "problem": "beams2d",
        "steps": [1, 2, 3],
        "series": {"Compliance": [1879.4, 612.0, 245.1]},
    }


@pytest.mark.unit
def test_thermoelastic_gets_a_series_per_objective_named_by_engibench():
    chart = convergence_chart(
        _result("thermoelastic2d", [555.0, 474.0, 0.0], [62.0, 70.0, 0.01])
    )

    assert chart is not None
    assert chart["series"] == {
        "Structural compliance": [555.0, 62.0],
        "Thermal compliance": [474.0, 70.0],
        "Volume fraction error": [0.0, 0.01],
    }


@pytest.mark.unit
def test_objectives_are_numbered_when_the_names_do_not_fit():
    """An unknown problem, or a value count unlike the problem's objectives."""
    unknown = convergence_chart(_result("not_a_problem", [1.0, 2.0], [0.5, 1.5]))
    mismatched = convergence_chart(_result("beams2d", [1.0, 2.0], [0.5, 1.5]))

    for chart in (unknown, mismatched):
        assert chart is not None
        assert list(chart["series"]) == ["Objective 1", "Objective 2"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "result",
    [
        _result("beams2d", [1.0], [0.5], success=False),
        _result("beams2d", [1.0]),  # a single point is no line
        {"success": True, "problem_type": "beams2d"},
        _result("beams2d", [], []),
    ],
)
def test_no_chart_without_a_successful_run_of_two_steps(result):
    assert convergence_chart(result) is None


@pytest.mark.unit
def test_charts_come_from_every_optimization_in_the_turn_and_nothing_else():
    run = _result("beams2d", [10.0], [5.0])
    messages = [
        AIMessage(content="optimizing"),
        _tool(run),
        _tool(run, name="simulate_design"),
        ToolMessage(
            content="Error: no such problem", tool_call_id="c2", name="optimize_design"
        ),
        _tool(_result("photonics2d", [0.1], [0.4])),
    ]

    charts = convergence_charts(messages)

    assert [c["problem"] for c in charts] == ["beams2d", "photonics2d"]
    assert list(charts[1]["series"]) == ["Total overlap"]


@pytest.mark.unit
def test_a_run_spanning_decades_is_drawn_on_a_log_scale():
    """beams2d can start near 10^9 and settle near 250: linear, it is a flat line."""
    spans = _objective_chart([1, 2, 3], "Compliance", [1.2e9, 600.0, 245.0]).to_dict()
    narrow = _objective_chart([1, 2, 3], "Compliance", [300.0, 260.0, 245.0]).to_dict()
    with_zero = _objective_chart([1, 2], "Error", [0.0, 0.04]).to_dict()

    assert spans["encoding"]["y"]["scale"] == {"type": "log"}
    assert spans["title"] == "Compliance (log scale)"
    for chart in (narrow, with_zero):
        assert "scale" not in chart["encoding"]["y"]


@pytest.mark.unit
def test_objectives_share_one_axis_as_a_fraction_of_their_maximum():
    spec = _relative_chart(
        [1, 2],
        {"Structural compliance": [500.0, 50.0], "Volume fraction error": [0.0, 0.0]},
    ).to_dict()

    rows = {(r["Objective"], r["Step"]): r for r in spec["data"]["values"]}
    assert rows["Structural compliance", 2]["Relative"] == pytest.approx(0.1)
    assert rows["Structural compliance", 2]["Value"] == 50.0
    assert rows["Volume fraction error", 1]["Relative"] == 0.0, (
        "all zero: no division by 0"
    )


@pytest.mark.unit
def test_an_answer_draws_its_stored_charts():
    def script(message):
        from src.ui.message_processing import display_message

        display_message(message, 0)

    single = convergence_chart(_result("beams2d", [10.0], [5.0]))
    multi = convergence_chart(
        _result("thermoelastic2d", [5.0, 4.0, 0.0], [1.0, 2.0, 0.1])
    )
    answer = {"role": "assistant", "content": "Done.", "charts": [single, multi]}

    app = AppTest.from_function(script, args=(answer,), default_timeout=60).run()

    assert not app.exception
    assert len(app.get("vega_lite_chart")) == 2
    assert [c.value for c in app.caption if c.value.startswith("Optimization")] == [
        "Optimization convergence · beams2d",
        "Optimization convergence · thermoelastic2d",
    ]
