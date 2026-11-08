"""The conditions a design was optimized under, saved beside its .npy.

`optimize_design` saves only the array. A later check of that design would then
have to trust the model to repeat the load position it optimized with, and a
wrong one gives a confident, wrong answer. `check_design_stiffness` reads this
record instead.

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

logger = logging.getLogger(__name__)

SUFFIX = ".conditions.json"
_SCHEMA = 1


def conditions_path(npy_path: str | Path) -> Path:
    """``beams2d_design_optimized_<ts>.npy`` -> ``...optimized_<ts>.conditions.json``."""
    return Path(npy_path).with_suffix(SUFFIX)


def _engibench_version() -> str | None:
    try:
        return version("engibench")
    except PackageNotFoundError:  # pragma: no cover - engibench is a dependency
        return None


def save_conditions(
    npy_path: str | Path, *, problem_type: str, problem: Any, seed: int
) -> None:
    """Record ``problem``'s conditions next to the design saved at ``npy_path``."""
    record = {
        "schema": _SCHEMA,
        "problem_type": problem_type,
        "problem_version": getattr(problem, "version", None),
        "engibench_version": _engibench_version(),
        "conditions": dataclasses.asdict(problem.conditions),
        "seed": seed,
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    conditions_path(npy_path).write_text(json.dumps(record, indent=1, default=float))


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
