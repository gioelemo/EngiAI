"""The conditions a design was optimized under, saved beside its .npy.

`optimize_design` saves only the array. A later check of that design would then
have to trust the model to repeat the load position it optimized with, and a
wrong one gives a confident, wrong answer. `check_design_stiffness` reads this
record instead, and so does the CAD agent's `import_design`, for where the
design is held and loaded.

A mask condition, thermoelastic2d's supports, loads and heat sinks, is kept as
the nodes it sets (``mask`` rebuilds it), with the ``boundary_conditions``
preset it came from: a dataset sample's preset can only be resolved again with
the 3.9 GB dataset.

Written only while the chat-only CAD tools are enabled
(``config.cad_tools_enabled``), so benchmark runs write no extra files.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import logging
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

SUFFIX = ".conditions.json"
_SCHEMA = 1
# The problems whose designs get a record: the stiffness check's, and
# thermoelastic2d, whose masks give the CAD agent its anchors.
PROBLEMS = ("beams2d", "beams3d", "thermoelastic2d")


def conditions_path(npy_path: str | Path) -> Path:
    """``beams2d_design_optimized_<ts>.npy`` -> ``...optimized_<ts>.conditions.json``."""
    return Path(npy_path).with_suffix(SUFFIX)


def _engibench_version() -> str | None:
    try:
        return version("engibench")
    except PackageNotFoundError:  # pragma: no cover - engibench is a dependency
        return None


def save_conditions(  # noqa: PLR0913
    npy_path: str | Path,
    *,
    problem_type: str,
    problem: Any,
    seed: int,
    config: dict[str, Any] | None = None,
    preset: str | None = None,
) -> None:
    """Record the conditions a design was optimized under, next to it at ``npy_path``.

    ``config`` is what the optimization ran with, and overrides ``problem``'s
    own conditions: thermoelastic2d takes its scalars and masks there, not when
    it is built, so its ``problem.conditions`` are only EngiBench's defaults.
    """
    conditions = {**dataclasses.asdict(problem.conditions), **(config or {})}
    record = {
        "schema": _SCHEMA,
        "problem_type": problem_type,
        "problem_version": getattr(problem, "version", None),
        "engibench_version": _engibench_version(),
        "conditions": {key: _sparse(value) for key, value in conditions.items()},
        "seed": seed,
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    if any(np.ndim(value) > 0 for value in conditions.values()):
        record["boundary_conditions"] = preset or "default"
    conditions_path(npy_path).write_text(json.dumps(record, indent=1, default=float))


def mask(value: Any) -> np.ndarray | None:
    """A mask condition as the array it was, from its record; None if it is not one."""
    if not (isinstance(value, dict) and {"shape", "nodes"} <= value.keys()):
        return None
    array = np.zeros(value["shape"], dtype=np.int64)
    if value["nodes"]:
        array[tuple(np.asarray(value["nodes"]).T)] = 1
    return array


def _sparse(value: Any) -> Any:
    """A mask as the nodes it sets: 4 masks of 65x65 nodes are otherwise 17k numbers."""
    if np.ndim(value) == 0:
        return value
    array = np.asarray(value)
    return {"shape": list(array.shape), "nodes": np.argwhere(array == 1).tolist()}


def load_conditions(npy_path: str | Path) -> dict[str, Any] | None:
    """The record saved with this design, or None if there is none or it is unreadable."""
    path = conditions_path(npy_path)
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        logger.warning("Unreadable design conditions at %s", path, exc_info=True)
        return None
    return record if record.get("schema") == _SCHEMA else None
