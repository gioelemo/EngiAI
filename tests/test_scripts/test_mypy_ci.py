"""CI's mypy sees the same environment as ``make lint``.

mypy used to run in its own job in ``lint.yaml``, which installed only mypy,
numpy, pytest, types-requests and langchain-core. Every other package was
missing there, so the job needed an ``ignore_missing_imports`` entry for each
one (#521 failed CI on ``altair``). It also meant a ``# type: ignore`` could be
needed in CI and unused locally, so ``warn_unused_ignores`` had to stay off and
dead ignores piled up: 69 of them.

mypy now runs in ``linux-test`` after the project's dependencies are installed,
at the version pinned in the ``dev`` extra. These tests keep it that way: a
second, minimal mypy job would bring both problems back.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"


def _steps(workflow: str, job: str) -> list[dict]:
    data = yaml.safe_load((WORKFLOWS / workflow).read_text())
    return data["jobs"][job]["steps"]


def _runs_mypy(step: dict) -> bool:
    return any(
        re.match(r"(python -m )?mypy\b", line.strip())
        for line in str(step.get("run", "")).splitlines()
    )


@pytest.mark.unit
def test_mypy_runs_after_the_dependencies_are_installed() -> None:
    steps = _steps("test.yml", "linux-test")
    install = next(
        i
        for i, s in enumerate(steps)
        if s.get("uses") == "./.github/actions/install-locked"
    )
    mypy = [i for i, s in enumerate(steps) if _runs_mypy(s)]

    assert mypy, "linux-test no longer runs mypy"
    assert all(i > install for i in mypy), (
        "linux-test runs mypy before the project's dependencies are installed"
    )


@pytest.mark.unit
def test_no_other_job_runs_mypy() -> None:
    """Anywhere else, mypy would check against a partial set of packages."""
    elsewhere = []
    for path in sorted(WORKFLOWS.glob("*.y*ml")):
        jobs = yaml.safe_load(path.read_text()).get("jobs", {})
        for name, job in jobs.items():
            if (path.name, name) == ("test.yml", "linux-test"):
                continue
            if any(_runs_mypy(step) for step in job.get("steps", [])):
                elsewhere.append(f"{path.name}:{name}")

    assert not elsewhere, f"mypy also runs in {elsewhere}; keep it in linux-test"


@pytest.mark.unit
def test_mypy_is_pinned_exactly() -> None:
    """``make lint`` and CI must run one mypy, or they disagree on what is unused."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    dev = pyproject["project"]["optional-dependencies"]["dev"]

    assert any(re.fullmatch(r"mypy==\d+\.\d+\.\d+", spec) for spec in dev), (
        f"pin mypy exactly in the dev extra, not {[s for s in dev if 'mypy' in s]}"
    )


@pytest.mark.unit
def test_unused_ignores_are_reported() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())

    assert pyproject["tool"]["mypy"]["warn_unused_ignores"] is True
