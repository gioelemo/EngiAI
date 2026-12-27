"""A design is scored against the dataset row its prompt was built from.

Prompt generation draws rows with replacement, and ``example_id`` is only the
prompt's position, so ``dataset[example_id]`` is another prompt's reference.
The scorer read it there until #601 rescored the stored trials. These tests pin
the forward fix: the row is recorded as ``dataset_row`` when the prompt is made,
and the harness, the scorer and the global metrics read only that.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from datasets import Dataset
from langchain_core.messages import HumanMessage, ToolMessage

from benchmarks.evaluations import compute_global_metrics as cgm
from benchmarks.shared import prompt_generation as pg
from benchmarks.shared.scorers import output_quality_scorer as oqs

N_ROWS = 20
BEAMS2D_DATASET = "IDEALLab/beams_2d_50_100_v0"


def _generate(num_samples: int, seed: int | None) -> tuple[list[dict], list[dict]]:
    """Prompts from a 20-row dataset, and the examples the creator was given."""
    dataset = Dataset.from_dict({"row": list(range(N_ROWS))})
    seen: list[dict] = []

    def creator(example, _include_targets, _style, _seed):
        seen.append(dict(example))
        return {"prompt": f"row {example['row']}"}

    with (
        patch.object(pg, "load_dataset", return_value=dataset),
        patch.object(
            pg, "get_problem_config", return_value=SimpleNamespace(dataset_name="x")
        ),
    ):
        prompts = pg.generate_prompts_from_huggingface(
            "beams2d", creator, num_samples=num_samples, seed=seed
        )
    return prompts, seen


@pytest.mark.unit
def test_prompt_records_the_row_it_was_built_from() -> None:
    seed, n = 3, 6
    prompts, seen = _generate(n, seed)

    drawn = [
        int(r) for r in np.random.default_rng(seed).choice(N_ROWS, n, replace=True)
    ]
    # Otherwise the test could not tell the row from the position.
    assert drawn != list(range(n))
    assert [p["dataset_row"] for p in prompts] == drawn
    assert [p["prompt"] for p in prompts] == [f"row {r}" for r in drawn]
    # example_id stays the position: it seeds each prompt's random parameters.
    assert [p["example_id"] for p in prompts] == list(range(n))
    assert [e["example_id"] for e in seen] == list(range(n))


@pytest.mark.unit
def test_whole_dataset_rows_are_their_positions() -> None:
    prompts, _ = _generate(N_ROWS, seed=1)
    assert [p["dataset_row"] for p in prompts] == list(range(N_ROWS))


def _design_output(design: np.ndarray) -> dict[str, Any]:
    tool_message = ToolMessage(
        content=json.dumps(
            {
                "optimized_design": design.tolist(),
                "final_compliance": 100.0,
                "success": True,
            }
        ),
        tool_call_id="t",
        name="simulate_design",
    )
    return {"messages": [HumanMessage(content="x"), tool_message], "response": "Done"}


def _beams2d_rows() -> tuple[list[dict[str, Any]], np.ndarray]:
    """Rows whose designs differ, and the design of row 7."""
    rng = np.random.default_rng(0)
    rows = [
        {
            "optimal_design": (rng.random((50, 100)) > 0.5).astype(float).tolist(),
            "c": 50.0 + i,
        }
        for i in range(N_ROWS)
    ]
    return rows, np.array(rows[7]["optimal_design"])


def _metadata(**extra: Any) -> dict[str, Any]:
    return {"problem_type": "beams2d", "dataset_name": BEAMS2D_DATASET, **extra}


@pytest.mark.unit
def test_scorer_compares_with_the_recorded_row_not_the_position() -> None:
    rows, design = _beams2d_rows()
    with patch.object(oqs, "get_hf_dataset", return_value=rows):
        result = oqs.score_output_quality(
            _design_output(design), {}, _metadata(example_id=0, dataset_row=7)
        )

    assert result["iou"] == pytest.approx(1.0)
    assert result["pixel_accuracy"] == pytest.approx(1.0)
    assert result["dataset_row"] == 7
    assert result["example_id"] == 0


@pytest.mark.unit
def test_scorer_refuses_a_prompt_without_a_row() -> None:
    rows, design = _beams2d_rows()
    with patch.object(oqs, "get_hf_dataset", return_value=rows) as get_dataset:
        result = oqs.score_output_quality(
            _design_output(design), {}, _metadata(example_id=7)
        )

    assert result["score"] == 0.0
    assert "iou" not in result
    assert "dataset_row" in result["reason"]
    get_dataset.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize("row", [-1, N_ROWS])
def test_scorer_refuses_a_row_outside_the_split(row: int) -> None:
    rows, design = _beams2d_rows()
    with patch.object(oqs, "get_hf_dataset", return_value=rows):
        result = oqs.score_output_quality(
            _design_output(design), {}, _metadata(example_id=0, dataset_row=row)
        )

    assert result["score"] == 0.0
    assert "iou" not in result
    assert f"Invalid dataset_row: {row}" in result["reason"]


@pytest.fixture
def ea():
    import benchmarks.evaluations.evaluate_agent as mod

    return mod


@pytest.mark.unit
def test_harness_forwards_the_row_to_the_scorer(ea) -> None:
    prompts = [
        {"prompt": "a", "conditions": {}, "example_id": 0, "dataset_row": 12},
        {"prompt": "b", "conditions": {}, "example_id": 1},
    ]
    examples = ea.prepare_evaluation_dataset(prompts, 2, {"dataset_name": ""})

    assert examples[0]["metadata"]["dataset_row"] == 12
    # Prompts without a dataset keep their metadata as it was.
    assert "dataset_row" not in examples[1]["metadata"]


@pytest.mark.unit
def test_harness_refuses_design_prompts_without_a_row(ea, capsys) -> None:
    prompts = [{"dataset_row": 4}, {"dataset_row": None}, {}]

    assert ea._prompts_record_dataset_rows("beams2d", BEAMS2D_DATASET, prompts, 1)
    assert not ea._prompts_record_dataset_rows("beams2d", BEAMS2D_DATASET, prompts, 3)
    out = capsys.readouterr().out
    assert "2 of 3 prompts name no dataset_row" in out
    assert "benchmarks/problems/beams2d/generate_prompts.py" in out


@pytest.mark.unit
def test_harness_does_not_check_problems_without_a_dataset(ea) -> None:
    assert ea._prompts_record_dataset_rows("rag_beams2d", "", [{}], 1)


@pytest.mark.unit
def test_global_metrics_read_the_recorded_row() -> None:
    entries: list[dict[str, Any]] = [
        {"design_found": True, "design": [[1.0]], "example_id": 0, "dataset_row": 7},
        {"design_found": True, "design": [[1.0]], "example_id": 1},
        {"design_found": False},
    ]
    designs, example_ids, rows, *_, n_failed = cgm.extract_valid_designs(entries)

    assert len(designs) == 2
    assert example_ids == [0, 1]
    assert rows == [7, None]
    assert n_failed == 1


@pytest.mark.unit
def test_optimality_gaps_use_the_recorded_row(capsys) -> None:
    reference = [{"c": 50.0}] * N_ROWS
    reference[7] = {"c": 100.0}
    histories = [[{"obj_values": 110.0}], [{"obj_values": 999.0}]]

    with patch.object(cgm, "get_hf_dataset", return_value=reference):
        iog, cog, fog = cgm.compute_optimality_gaps(
            histories, [7, None], BEAMS2D_DATASET, "beams2d"
        )

    # Row 7's reference, not row 0's (which gives 60), and the trial without a
    # row left out rather than compared with anything.
    assert (iog, cog, fog) == (10.0, 10.0, 10.0)
    assert "1 design(s) have no dataset_row" in capsys.readouterr().out
