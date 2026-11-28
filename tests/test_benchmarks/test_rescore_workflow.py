"""Tests for the offline workflow rescoring (benchmarks/evaluations/rescore_workflow.py).

The script corrects two scorer errors from stored trial records. These tests pin the
behaviour each correction depends on, on a small synthetic dataset:

- the reference row is the one the prompt was generated from, found by conditions and
  target and confirmed by the seeded draw, never the loop index;
- the conditional branch is judged on the agent's own simulated value, not the
  dataset's;
- design quality no longer scores watertightness, and the check that reproduces the
  submitted scores still uses the six-term formula they were computed with.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from benchmarks.evaluations import rescore_workflow as rw

pytestmark = pytest.mark.unit

CONDITION_KEYS = ("volfrac", "forcedist", "rmin")
N_ROWS = 8
SHAPE = (4, 6)


@pytest.fixture
def dataset() -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Eight rows with distinct conditions, targets and designs."""
    rng = np.random.default_rng(0)
    rows = [
        {
            "volfrac": 0.2 + 0.05 * i,
            "forcedist": 0.1 * i,
            "rmin": 1.5 + 0.5 * i,
            "c": 10.0 + i,
            "optimal_design": (rng.random(SHAPE) > 0.5).astype(float).tolist(),
        }
        for i in range(N_ROWS)
    ]
    conditions = np.array([[r[k] for k in CONDITION_KEYS] for r in rows])
    targets = np.array([r["c"] for r in rows])
    return rows, conditions, targets


def drawn_row(seed: int, example_id: int) -> int:
    """The row ``generate_prompts_from_huggingface`` samples for this prompt."""
    return int(
        np.random.default_rng(seed).choice(N_ROWS, rw.N_SAMPLES, replace=True)[
            example_id
        ]
    )


def prompt_for(rows: list[dict[str, Any]], row: int, **extra: Any) -> dict[str, Any]:
    """A prompt generated from ``row``, as stored in the prompt files."""
    return {
        "conditions": {k: rows[row][k] for k in CONDITION_KEYS},
        "target": {"compliance": rows[row]["c"]},
        **extra,
    }


# --------------------------------------------------------------------- reference row


def test_row_is_the_sampled_one_not_the_loop_index(dataset) -> None:
    rows, conditions, targets = dataset
    seed, example_id = 3, 2
    row = drawn_row(seed, example_id)
    assert row != example_id, (
        "fixture must separate the two, or the test proves nothing"
    )
    prompt = prompt_for(rows, row)

    found = rw.resolve_dataset_row(
        prompt["conditions"],
        prompt["target"]["compliance"],
        conditions,
        targets,
        CONDITION_KEYS,
        seed,
        example_id,
    )

    assert found == row


def test_row_must_be_unique(dataset) -> None:
    rows, conditions, targets = dataset
    seed, example_id = 3, 2
    row = drawn_row(seed, example_id)
    duplicated = np.vstack([conditions, conditions[row]])
    duplicated_targets = np.append(targets, targets[row])

    with pytest.raises(rw.RescoreError, match="2 dataset rows"):
        rw.resolve_dataset_row(
            prompt_for(rows, row)["conditions"],
            targets[row],
            duplicated,
            duplicated_targets,
            CONDITION_KEYS,
            seed,
            example_id,
        )


def test_row_must_agree_with_the_seeded_draw(dataset) -> None:
    rows, conditions, targets = dataset
    seed, example_id = 3, 2
    other = (drawn_row(seed, example_id) + 1) % N_ROWS

    with pytest.raises(rw.RescoreError, match="seeded draw"):
        rw.resolve_dataset_row(
            prompt_for(rows, other)["conditions"],
            targets[other],
            conditions,
            targets,
            CONDITION_KEYS,
            seed,
            example_id,
        )


# ---------------------------------------------------------------- conditional branch

CONDITIONAL: dict[str, Any] = {
    "conditional": True,
    "compliance_threshold": 100.0,
    "branch_high": {"threshold": 0.4, "mirror_y": True},
    "branch_low": {"threshold": 0.6, "mirror_y": False},
    "common": {"scale_xy": 2.0, "scale_z": 10.0},
}


def conditional_record(agent_value: float, branch: dict[str, Any]) -> dict[str, Any]:
    """A conditional trial whose agent exported with ``branch``'s parameters."""
    return {
        "example_id": 0,
        "agent_compliance": agent_value,
        "task_completion_score": 0.0,
        "stl_threshold_actual": branch["threshold"],
        "stl_mirror_y_actual": branch["mirror_y"],
        "stl_scale_xy_actual": CONDITIONAL["common"]["scale_xy"],
        "stl_scale_z_actual": CONDITIONAL["common"]["scale_z"],
    }


@pytest.mark.parametrize(
    ("agent_value", "branch", "expected"),
    [
        (150.0, CONDITIONAL["branch_high"], 1.0),
        (150.0, CONDITIONAL["branch_low"], 0.0),
        (50.0, CONDITIONAL["branch_low"], 1.0),
        (50.0, CONDITIONAL["branch_high"], 0.0),
    ],
)
def test_branch_is_judged_on_the_agents_own_simulation(
    agent_value: float, branch: dict[str, Any], expected: float
) -> None:
    # The dataset target sits on the other side of the threshold from the agent's
    # value in half of these cases; it must not matter.
    prompt = {"stl_expected_params": CONDITIONAL, "target": {"compliance": 75.0}}

    score, _ = rw.conditional_task_completion(
        conditional_record(agent_value, branch), prompt, "compliance"
    )

    assert score == expected


def test_conditional_prompt_stored_as_repr_is_parsed() -> None:
    prompt = {"stl_expected_params": repr(CONDITIONAL)}

    score, branch = rw.conditional_task_completion(
        conditional_record(150.0, CONDITIONAL["branch_high"]), prompt, "compliance"
    )

    assert (score, branch) == (1.0, "high")


def test_trial_without_export_keeps_its_recorded_score() -> None:
    record = {"example_id": 0, "agent_compliance": 150.0, "task_completion_score": 0.0}

    score, branch = rw.conditional_task_completion(
        record, {"stl_expected_params": CONDITIONAL}, "compliance"
    )

    assert (score, branch) == (0.0, None)


def test_first_export_of_a_multi_export_trial_is_used() -> None:
    record = {
        "export_a_stl_threshold_actual": 0.4,
        "export_a_stl_scale_xy_actual": 2.0,
        "export_a_stl_scale_z_actual": 10.0,
        "export_a_stl_mirror_y_actual": True,
        "export_b_stl_threshold_actual": 0.6,
    }

    assert rw.first_export_params(record) == {
        "threshold": 0.4,
        "scale_xy": 2.0,
        "scale_z": 10.0,
        "mirror_y": True,
    }


# ------------------------------------------------------------------- design quality


def scored_record(**terms: Any) -> dict[str, Any]:
    record = {
        "iou": 1.0,
        "pixel_accuracy": 1.0,
        "constraint_score": 1.0,
        "objective_score": 1.0,
        "connected_design": True,
        "is_watertight": False,
        "efficiency_ratio": 1.0,
        "task_completion_score": 1.0,
    }
    record.update(terms)
    return record


def test_registry_no_longer_scores_watertightness() -> None:
    weights = rw.get_problem_config("beams2d").get_metric_weights("design_quality")

    assert "watertightness" not in weights
    assert sum(weights.values()) == pytest.approx(1.0)
    # The original weights keep their ratios.
    assert weights["iou"] / weights["pixel_accuracy"] == pytest.approx(0.31 / 0.19)


def test_design_quality_ignores_watertightness() -> None:
    weights = rw.get_problem_config("beams2d").get_metric_weights("design_quality")

    perfect_but_open = rw.design_quality(scored_record(is_watertight=False), weights)
    perfect_and_closed = rw.design_quality(scored_record(is_watertight=True), weights)

    assert perfect_but_open == perfect_and_closed == pytest.approx(1.0)


def test_design_quality_is_the_weighted_mean_of_its_terms() -> None:
    weights = rw.get_problem_config("beams2d").get_metric_weights("design_quality")
    record = scored_record(iou=0.5, connected_design=False)

    expected = (0.31 * 0.5 + 0.19 + 0.12 + 0.15 + 0.0) / 0.89

    assert rw.design_quality(record, weights) == pytest.approx(expected)


def test_submitted_scores_reproduce_with_the_six_term_formula() -> None:
    record = scored_record(iou=0.4, is_watertight=False)
    categories = {
        "design_quality": 0.65,
        "tool_efficiency": 0.20,
        "task_completion": 0.15,
    }
    record["design_quality_score"] = rw.design_quality(
        record, rw.SUBMITTED_DESIGN_QUALITY_WEIGHTS
    )
    record["combined_overall_score"] = rw.combined_score(
        record, record["design_quality_score"], categories
    )

    rw._check_reproduces_submitted(record, categories)  # does not raise

    record["design_quality_score"] += 0.01
    with pytest.raises(rw.RescoreError, match="does not reproduce"):
        rw._check_reproduces_submitted(record, categories)


def test_correct_abstention_counts_as_full_design_quality() -> None:
    categories = {
        "design_quality": 0.65,
        "tool_efficiency": 0.20,
        "task_completion": 0.15,
    }
    abstained = {
        "design_found": False,
        "task_completion_score": 1.0,
        "efficiency_ratio": 1.0,
    }
    guessed = {
        "design_found": False,
        "task_completion_score": 0.0,
        "efficiency_ratio": 1.0,
    }

    assert rw.combined_score(abstained, None, categories) == pytest.approx(1.0)
    assert rw.combined_score(guessed, None, categories) == pytest.approx(0.20)


# ----------------------------------------------------------------------- end to end


def test_rescore_record_compares_with_the_sampled_row(dataset, monkeypatch) -> None:
    rows, conditions, targets = dataset
    seed, example_id = 3, 2
    row = drawn_row(seed, example_id)
    categories = {
        "design_quality": 0.65,
        "tool_efficiency": 0.20,
        "task_completion": 0.15,
    }
    record = scored_record(
        seed=seed,
        example_id=example_id,
        prompt_style="full",
        design=rows[row]["optimal_design"],  # the agent found the reference optimum
        target_compliance=rows[row]["c"],
        iou=0.1,  # as submitted: against the loop-index row
        pixel_accuracy=0.2,
        mse=0.3,
    )
    record["design_quality_score"] = rw.design_quality(
        record, rw.SUBMITTED_DESIGN_QUALITY_WEIGHTS
    )
    record["combined_overall_score"] = rw.combined_score(
        record, record["design_quality_score"], categories
    )
    monkeypatch.setattr(rw, "reexport_watertight", lambda *_: pytest.fail("no export"))

    out = rw.rescore_record(
        record, prompt_for(rows, row), "beams2d", rows, conditions, targets
    )

    assert out["dataset_row"] == row
    assert (out["iou"], out["pixel_accuracy"], out["mse"]) == (1.0, 1.0, 0.0)
    assert out["iou_submitted"] == 0.1
    assert out["design_quality_score"] == pytest.approx(1.0)
    assert out["combined_overall_score"] == pytest.approx(1.0)


def test_rescore_record_rejects_a_prompt_from_another_trial(dataset) -> None:
    rows, conditions, targets = dataset
    record = scored_record(seed=3, example_id=2, target_compliance=999.0)

    with pytest.raises(rw.RescoreError, match="prompt target"):
        rw.rescore_record(
            record,
            prompt_for(rows, drawn_row(3, 2)),
            "beams2d",
            rows,
            conditions,
            targets,
        )


def test_reexport_of_a_solid_block_is_watertight() -> None:
    design = np.zeros((6, 8))
    design[1:5, 2:7] = 1.0
    params = {"threshold": 0.5, "scale_xy": 1.0, "scale_z": 5.0, "mirror_y": False}

    assert rw.reexport_watertight(design, "beams2d", params)
