"""Rescore stored workflow trials after two scorer corrections, without re-running agents.

The workflow benchmark (beams2d, photonics2d) was scored with two errors that this
script corrects offline, from the per-trial records that ``extract_data.py`` wrote
(``design_data.json`` with the ``design`` arrays kept):

1. **Reference row.** ``generate_prompts_from_huggingface`` samples dataset rows but
   records the loop index as ``example_id``, and ``output_quality_scorer`` read the
   reference design from ``dataset[example_id]``. IoU, pixel accuracy and MSE were
   therefore computed against another prompt's optimum. Here the row is resolved from
   the prompt's own conditions and target, and checked against the seeded draw that
   produced it.
2. **Conditional branch.** In ``workflow-conditional`` the prompt tells the agent to
   choose its export parameters from its own ``simulate_design`` result, but the
   scorer chose the correct branch from the reference design's objective. Here the
   branch is resolved from the agent's simulated value, which the record keeps as
   ``agent_<objective>`` (the value the agent saw; checked against the Weave traces
   for all 120 conditional trials of the JMD paper).

It also re-exports every exported design with the current STL exporter and the
parameters the agent passed, so watertightness reflects the repaired exporter. It is
reported, not scored: design quality uses the registry's current weights, which leave
it out because it measures the exporter rather than the agent.

Nothing here simulates or optimizes: objective, constraint, connectivity and tool-use
scores are taken from the record as computed during the run. The only library work is
numpy on the stored arrays, the cached HuggingFace dataset (whose stored targets must
match exactly, or the trial is rejected), and the STL exporter.

Usage::

    python benchmarks/evaluations/rescore_workflow.py \
        --results-dir benchmarks/evaluations/results/models_backup_200ep_20260713 \
        --out-dir benchmarks/evaluations/results/rescored_2026-11
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.shared.problem_registry import get_problem_config
from benchmarks.shared.scorers.output_quality_scorer import (
    _calculate_constraint_score,
    _calculate_design_metrics,
    _check_design_connectivity,
)
from benchmarks.shared.scorers.task_completion_scorer import (
    _resolve_conditional_params,
    _validate_stl_parameters,
)

logger = logging.getLogger(__name__)

WORKFLOW_PROBLEMS = ("beams2d", "photonics2d")
N_SAMPLES = 5  # prompts per seed in the paper's workflow grid
TARGET_RTOL = 1e-9

# Per problem: dataset condition columns, the dataset's objective column, and the
# prompt/record key under which that objective is stored.
PROBLEM_FIELDS: dict[str, tuple[tuple[str, ...], str, str]] = {
    "beams2d": (("volfrac", "forcedist", "rmin"), "c", "compliance"),
    "photonics2d": (
        ("lambda1", "lambda2", "blur_radius"),
        "total_overlap",
        "total_overlap",
    ),
}


class RescoreError(RuntimeError):
    """A stored trial does not match its prompt or the dataset; never guessed past."""


def _as_dict(value: Any) -> dict[str, Any]:
    """Prompt files store some nested fields as dicts and some as their repr."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, dict):
            return parsed
    return {}


def resolve_dataset_row(  # noqa: PLR0913 - the row is pinned by all of these
    conditions: dict[str, Any],
    target_value: float | None,
    dataset_conditions: np.ndarray,
    dataset_targets: np.ndarray,
    condition_keys: tuple[str, ...],
    seed: int,
    example_id: int,
) -> int:
    """The test-split row a prompt was generated from.

    Matched on the prompt's conditions and target, then checked against the seeded
    draw in ``generate_prompts_from_huggingface``. Both must agree on one row.
    """
    wanted = np.array([float(conditions[k]) for k in condition_keys])
    rows = np.flatnonzero(
        np.all(np.isclose(dataset_conditions, wanted, rtol=0, atol=1e-9), axis=1)
    )
    if target_value is not None:
        rows = rows[
            np.isclose(dataset_targets[rows], target_value, rtol=TARGET_RTOL, atol=0)
        ]
    if len(rows) != 1:
        msg = f"seed {seed} example {example_id}: {len(rows)} dataset rows match the prompt"
        raise RescoreError(msg)
    drawn = int(
        np.random.default_rng(seed).choice(
            len(dataset_targets), N_SAMPLES, replace=True
        )[example_id]
    )
    if drawn != int(rows[0]):
        msg = f"seed {seed} example {example_id}: matched row {rows[0]} but the seeded draw gives {drawn}"
        raise RescoreError(msg)
    return int(rows[0])


def first_export_params(record: dict[str, Any]) -> dict[str, Any] | None:
    """Parameters of the agent's first STL export, as the scorer validated them."""
    for prefix in ("stl_", "export_a_stl_"):
        if record.get(f"{prefix}threshold_actual") is not None:
            return {
                "threshold": record[f"{prefix}threshold_actual"],
                "scale_xy": record[f"{prefix}scale_xy_actual"],
                "scale_z": record[f"{prefix}scale_z_actual"],
                "mirror_y": bool(record[f"{prefix}mirror_y_actual"]),
            }
    return None


def conditional_task_completion(
    record: dict[str, Any], prompt: dict[str, Any], objective_key: str
) -> tuple[float, str | None]:
    """Task completion of a workflow-conditional trial, judged on the agent's own simulation.

    A trial that never exported (or whose export failed) keeps its recorded score,
    which is already 0: the correction concerns only which branch is correct.
    """
    params = first_export_params(record)
    agent_value = record.get(f"agent_{objective_key}")
    if params is None or agent_value is None:
        return float(record.get("task_completion_score") or 0.0), None
    expected = _as_dict(prompt.get("stl_expected_params"))
    resolved, branch = _resolve_conditional_params(
        conditional_params=expected,
        target={expected.get("objective_field", "compliance"): float(agent_value)},
        example_id=int(record["example_id"]),
    )
    actual = {**params, "mirrored": params["mirror_y"]}
    score, _ = _validate_stl_parameters(
        stl_details=actual,
        expected_params=resolved,
        example_id=int(record["example_id"]),
    )
    return float(score), str(branch.get("conditional_correct_branch"))


def reexport_watertight(
    design: np.ndarray, problem: str, params: dict[str, Any]
) -> bool:
    """Whether the current exporter makes a closed solid from this design and these parameters."""
    from src.tools.stl_export import _build_mesh, _prepare_field  # noqa: PLC0415 - heavy imports

    field = _prepare_field(design, problem, params["mirror_y"])
    mesh = _build_mesh(
        field,
        threshold=float(params["threshold"]),
        scale_xy=float(params["scale_xy"]),
        scale_z=float(params["scale_z"]),
        smooth_sigma=0.0,
        fill_holes=False,
        min_component_area=0,
    )
    return bool(mesh.is_watertight and mesh.is_volume)


# The design-quality weights the JMD submission was scored with, watertightness
# included. Used only to check that a record reproduces its submitted scores; the
# corrected scores use the registry's current weights, which no longer score it.
SUBMITTED_DESIGN_QUALITY_WEIGHTS: dict[str, float] = {
    "iou": 0.31,
    "pixel_accuracy": 0.19,
    "constraint_match": 0.12,
    "objective_match": 0.15,
    "connectivity": 0.12,
    "watertightness": 0.11,
}


def design_quality(record: dict[str, Any], weights: dict[str, float]) -> float:
    """``output_quality_scorer``'s design quality from a record: the weighted mean of its terms."""
    terms = {
        "iou": record.get("iou") or 0.0,
        "pixel_accuracy": record.get("pixel_accuracy") or 0.0,
        "constraint_match": record.get("constraint_score") or 0.0,
        "objective_match": record.get("objective_score") or 0.0,
        "connectivity": 1.0 if record.get("connected_design") else 0.0,
        "watertightness": 1.0 if record.get("is_watertight") else 0.0,
    }
    used = {name: weight for name, weight in weights.items() if name in terms}
    return sum(w * terms[name] for name, w in used.items()) / sum(used.values())


def combined_score(
    record: dict[str, Any], dq: float | None, category_weights: dict[str, float]
) -> float:
    """``extract_data._compute_combined_overall_score`` for a workflow trial."""
    tc = float(record.get("task_completion_score") or 0.0)
    if dq is None and not record.get("design_found", True) and tc == 1.0:
        dq = 1.0  # correct abstention on an underspecified (Natural) prompt
    score = category_weights["design_quality"] * (dq or 0.0)
    if record.get("efficiency_ratio") is not None:
        score += category_weights["tool_efficiency"] * float(record["efficiency_ratio"])
    return score + category_weights["task_completion"] * tc


def _check_reproduces_submitted(
    record: dict[str, Any], category_weights: dict[str, float]
) -> None:
    """Recompute the submitted scores from the record's own terms; they must match.

    Guards the formulas above against drifting from the ones the run used: if they
    cannot reproduce the submitted design-quality and combined scores, any corrected
    score they produce is not comparable either.
    """
    submitted_dq = record.get("design_quality_score")
    if submitted_dq is not None:
        dq = design_quality(record, SUBMITTED_DESIGN_QUALITY_WEIGHTS)
        if not np.isclose(dq, submitted_dq, rtol=0, atol=1e-9):
            msg = f"design quality {dq} does not reproduce the submitted {submitted_dq}"
            raise RescoreError(msg)
    submitted_co = record.get("combined_overall_score")
    if submitted_co is not None:
        co = combined_score(record, submitted_dq, category_weights)
        if not np.isclose(co, submitted_co, rtol=0, atol=1e-9):
            msg = f"combined score {co} does not reproduce the submitted {submitted_co}"
            raise RescoreError(msg)


def rescore_record(  # noqa: PLR0913
    record: dict[str, Any],
    prompt: dict[str, Any],
    problem: str,
    dataset: Any,
    dataset_conditions: np.ndarray,
    dataset_targets: np.ndarray,
) -> dict[str, Any]:
    """One trial, rescored. The submitted values are kept under ``*_submitted``."""
    condition_keys, _, objective_key = PROBLEM_FIELDS[problem]
    seed, example_id = int(record["seed"]), int(record["example_id"])
    target = _as_dict(prompt.get("target")).get(objective_key)
    stored_target = record.get(f"target_{objective_key}")
    if (
        target is not None
        and stored_target is not None
        and not np.isclose(target, stored_target, rtol=TARGET_RTOL)
    ):
        msg = f"seed {seed} example {example_id}: prompt target {target} != record target {stored_target}"
        raise RescoreError(msg)

    config = get_problem_config(problem)
    weights = config.get_metric_weights("design_quality")
    category_weights = {k: v["weight"] for k, v in config.score_categories.items()}
    _check_reproduces_submitted(record, category_weights)

    row = resolve_dataset_row(
        _as_dict(prompt["conditions"]),
        target,
        dataset_conditions,
        dataset_targets,
        condition_keys,
        seed,
        example_id,
    )
    out = dict(record)
    out["dataset_row"] = row
    for key in (
        "iou",
        "pixel_accuracy",
        "mse",
        "task_completion_score",
        "is_watertight",
        "design_quality_score",
        "combined_overall_score",
    ):
        out[f"{key}_submitted"] = record.get(key)

    design = record.get("design")
    array = None
    if design is not None:
        array = np.asarray(design, dtype=float)
        array = array[0] if array.ndim == 3 else array  # noqa: PLR2004
        reference = np.asarray(dataset[row]["optimal_design"], dtype=float)
        out.update(_calculate_design_metrics(array, reference))
        if record.get("design_restored_from"):
            # The recorded constraint and connectivity were computed on the other
            # trial's design; recompute them on this one, as the scorer does.
            out.update(_check_design_connectivity(array))
            out["constraint_score"], _ = _calculate_constraint_score(
                array, _as_dict(prompt["conditions"]), config, example_id
            )

    if record.get("prompt_style") == "workflow-conditional":
        out["task_completion_score"], out["conditional_branch_from_agent"] = (
            conditional_task_completion(record, prompt, objective_key)
        )
        out["success_rate"] = out["task_completion_score"]

    params = first_export_params(record)
    if params is not None and array is not None:
        out["is_watertight"] = reexport_watertight(array, problem, params)
    elif record.get("is_watertight") is not None:
        # An export the scorer did not validate (an unprompted one in Full, say)
        # left no parameters, so it cannot be regenerated. Its recorded value came
        # from the old exporter, which made no closed mesh for anyone; reported
        # next to regenerated meshes it would read as a result, so drop it.
        out["is_watertight"] = None

    out["design_quality_score"] = (
        design_quality(out, weights) if design is not None else None
    )
    out["combined_overall_score"] = combined_score(
        out, out["design_quality_score"], category_weights
    )
    return out


# Records whose stored designs were exchanged in storage, as pairs of
# (model, problem, style, seed, example_id). Each holds, byte for byte, the design
# every model produced for the other's prompt, while its own simulated compliance
# matches its own prompt: the optimization was right, the stored array is not.
# Found by comparing every stored design with the designs all models produced for
# each prompt; these were the only matches to another prompt, on either problem.
SWAPPED_DESIGNS: tuple[tuple[tuple[str, str, str, int, int], ...], ...] = (
    (
        (
            "google_genai_gemini-3-flash-preview",
            "beams2d",
            "workflow-conditional",
            3,
            3,
        ),
        (
            "google_genai_gemini-3-flash-preview",
            "beams2d",
            "workflow-derived-params",
            3,
            0,
        ),
    ),
)
VOLFRAC_ATOL = 1e-3


def restore_swapped_designs(
    records: dict[tuple[str, str, str, int, int], dict[str, Any]],
    prompt_for: Callable[[str, int, int], dict[str, Any]],
) -> None:
    """Put the designs listed in ``SWAPPED_DESIGNS`` back, after checking the swap.

    Each design's volume fraction must equal the other record's prompt and differ
    from its own, or nothing is changed. The record keeps a note of the swap.
    """
    for first, second in SWAPPED_DESIGNS:
        if first not in records or second not in records:
            continue
        pair = (records[first], records[second])
        for (key, record), other in zip(
            ((first, pair[0]), (second, pair[1])), (second, first), strict=True
        ):
            stored = float(np.asarray(record["design"], dtype=float).mean())
            own = float(
                _as_dict(prompt_for(key[2], key[3], key[4])["conditions"])["volfrac"]
            )
            theirs = float(
                _as_dict(prompt_for(other[2], other[3], other[4])["conditions"])[
                    "volfrac"
                ]
            )
            if abs(stored - theirs) > VOLFRAC_ATOL or abs(stored - own) <= VOLFRAC_ATOL:
                msg = f"{key}: stored volume fraction {stored} is not the swapped one ({theirs})"
                raise RescoreError(msg)
        pair[0]["design"], pair[1]["design"] = pair[1]["design"], pair[0]["design"]
        pair[0]["design_restored_from"] = list(second)
        pair[1]["design_restored_from"] = list(first)


def _load_dataset(problem: str) -> tuple[Any, np.ndarray, np.ndarray]:
    from datasets import load_dataset  # noqa: PLC0415 - heavy import

    condition_keys, objective_column, _ = PROBLEM_FIELDS[problem]
    name = get_problem_config(problem).dataset_name
    if problem == "photonics2d":
        # The paper's Photonics2D runs used v0 (its reference values match v0's test
        # split and none of v1's); the registry has since moved to v1.
        name = name.replace("_v1", "_v0")
    test = load_dataset(name, split="test")
    conditions = np.column_stack(
        [np.asarray(test[k], dtype=float) for k in condition_keys]
    )
    return test, conditions, np.asarray(test[objective_column], dtype=float)


class PromptFiles:
    """The stored prompt files of one problem, read on first use."""

    def __init__(self, root: Path, problem: str) -> None:
        self._dir = root / problem / "data" / "generated"
        self._template = get_problem_config(problem).prompt_file_template
        self._files: dict[tuple[str, int], list[dict[str, Any]]] = {}

    def __call__(self, style: str, seed: int, example_id: int) -> dict[str, Any]:
        """The prompt of one trial."""
        if (style, seed) not in self._files:
            name = self._template.format(
                n_samples=N_SAMPLES, split="test", style=style, seed=seed
            )
            self._files[style, seed] = json.loads((self._dir / name).read_text())
        return self._files[style, seed][example_id]


def _summary_row(
    model: str, problem: str, style: str, records: list[dict[str, Any]]
) -> dict[str, Any]:
    def mean(key: str) -> float | None:
        values = [float(r[key]) for r in records if r.get(key) is not None]
        return round(float(np.mean(values)), 4) if values else None

    row: dict[str, Any] = {
        "model": model,
        "problem": problem,
        "style": style,
        "n": len(records),
    }
    for key in (
        "iou",
        "pixel_accuracy",
        "task_completion_score",
        "is_watertight",
        "design_quality_score",
        "combined_overall_score",
    ):
        row[f"{key}_submitted"] = mean(f"{key}_submitted")
        row[key] = mean(key)
    return row


def main(argv: list[str] | None = None) -> int:
    """Rescore every workflow cell under ``--results-dir`` into ``--out-dir``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Results tree with design_data.json files that still hold the design arrays",
    )
    parser.add_argument(
        "--prompts-root",
        type=Path,
        default=Path("benchmarks/problems"),
        help="Root holding <problem>/data/generated/<prompt files>",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--problem",
        choices=list(WORKFLOW_PROBLEMS),
        nargs="+",
        default=list(WORKFLOW_PROBLEMS),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    summary: list[dict[str, Any]] = []
    for problem in args.problem:
        dataset, conditions, targets = _load_dataset(problem)
        prompt_for = PromptFiles(args.prompts_root, problem)

        cells = {
            path: json.loads(path.read_text())
            for path in sorted(
                args.results_dir.glob(f"*/{problem}/*/no_rag/design_data.json")
            )
        }
        by_key = {
            (
                path.parts[-5],
                problem,
                path.parts[-3],
                int(r["seed"]),
                int(r["example_id"]),
            ): r
            for path, records in cells.items()
            for r in records
        }
        restore_swapped_designs(by_key, prompt_for)

        for path, records in cells.items():
            model, style = path.parts[-5], path.parts[-3]
            rescored = [
                rescore_record(
                    record,
                    prompt_for(style, int(record["seed"]), int(record["example_id"])),
                    problem,
                    dataset,
                    conditions,
                    targets,
                )
                for record in records
            ]
            out_path = args.out_dir / path.relative_to(args.results_dir)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(rescored))
            summary.append(_summary_row(model, problem, style, rescored))
            print(f"{problem:12} {style:26} {model:40} n={len(rescored)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "rescore_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"\nwrote {args.out_dir / 'rescore_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
