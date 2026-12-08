"""Design quality scores the agent's design, not the STL exporter.

Watertightness was a design-quality term until the JMD revision. Every agent that
passes the same export parameters gets the same mesh, so the term measured the
exporter, and the exporter of the submitted runs made no closed mesh at all. It is
now reported (``is_watertight``) but not scored, and the remaining weights keep
their ratios, rescaled to sum to one.
"""

from __future__ import annotations

import pytest

from benchmarks.shared.problem_registry import PROBLEMS, get_problem_config
from benchmarks.shared.scorers.output_quality_scorer import _compute_hierarchical_score

pytestmark = pytest.mark.unit

DESIGN_PROBLEMS = ("beams2d", "photonics2d", "thermoelastic2d")


def metrics(*, watertight: bool, iou: float = 1.0) -> dict:
    return {
        "design_metrics": {"iou": iou, "pixel_accuracy": 1.0},
        "constraint_score": 1.0,
        "objective_score": 1.0,
        "connectivity_metrics": {"connected_design": True},
        "watertightness_metrics": {"is_watertight": watertight},
    }


@pytest.mark.parametrize("problem", DESIGN_PROBLEMS)
def test_watertightness_does_not_change_design_quality(problem: str) -> None:
    config = get_problem_config(problem)

    _, open_mesh = _compute_hierarchical_score(config, metrics(watertight=False), {})
    _, closed_mesh = _compute_hierarchical_score(config, metrics(watertight=True), {})

    assert open_mesh["design_quality"] == closed_mesh["design_quality"]
    assert open_mesh["design_quality"] == pytest.approx(1.0)


def test_design_quality_keeps_the_published_ratios() -> None:
    config = get_problem_config("beams2d")

    _, scores = _compute_hierarchical_score(
        config, metrics(watertight=False, iou=0.0), {}
    )

    # Everything perfect except IoU, whose published weight is 0.31 of 0.89.
    assert scores["design_quality"] == pytest.approx(1 - 0.31 / 0.89)


@pytest.mark.parametrize("name", sorted(PROBLEMS))
def test_no_problem_scores_watertightness(name: str) -> None:
    weights = PROBLEMS[name].get_metric_weights("design_quality")

    assert "watertightness" not in weights
