"""Guards that the mypy job type-checks against the versions the app ships.

``.github/workflows/lint.yaml`` runs bare ``mypy`` after installing a deliberately
minimal set of packages -- mypy itself plus the few whose stubs the type check
actually needs. Anything version-pinned in that line is a second copy of a pin
that already lives in ``pyproject.toml``, and the two drifted: the job installed
``langchain-core==1.6.2`` for months while the project moved to ``1.6.7`` through
dependabot, so mypy was checking against a langchain-core nobody ran.

The failure is silent in the direction that matters. A breaking type change
between the two versions passes CI and lands, because the job never sees the
version that ships. Nothing at run time reports the mismatch either.

The job now reads langchain-core's version from ``pyproject.toml`` instead of
carrying a copy. Dependabot bumps ``pyproject.toml`` only, so the copy went stale
on every langchain release (#484, #495) and someone had to push the fix onto the
dependabot branch by hand. The last two tests run that lookup and refuse a
hardcoded pin coming back; the first two still check anything else pinned there.

Same shape as ``test_mmore_pin_consistency``: parse what a human edits, as text,
with no network and no installed packages required, so it runs anywhere CI does.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_LINT_WORKFLOW = _ROOT / ".github" / "workflows" / "lint.yaml"
_PYPROJECT = _ROOT / "pyproject.toml"

# Installed for stubs only, and intentionally not pinned in pyproject.
_TOOLING_ONLY = {"mypy", "numpy", "pytest", "types-requests"}


def _workflow_pins() -> dict[str, str]:
    """Every ``name==version`` the lint workflow installs."""
    text = _LINT_WORKFLOW.read_text()
    return dict(re.findall(r"([A-Za-z0-9_.-]+)==([0-9][A-Za-z0-9_.*+!-]*)", text))


def _project_pins() -> dict[str, str]:
    """Every ``name==version`` in the project's own dependency list."""
    data = tomllib.loads(_PYPROJECT.read_text())
    deps = list(data["project"]["dependencies"])
    for extra in data["project"].get("optional-dependencies", {}).values():
        deps.extend(extra)
    pins: dict[str, str] = {}
    for spec in deps:
        match = re.fullmatch(
            r"([A-Za-z0-9_.-]+)==([0-9][A-Za-z0-9_.*+!-]*)", spec.strip()
        )
        if match:
            pins[match.group(1).lower()] = match.group(2)
    return pins


@pytest.mark.unit
def test_lint_workflow_pins_match_pyproject() -> None:
    """A version pinned in the mypy job must match the one the project ships."""
    project = _project_pins()
    mismatches = {
        name: (version, project[name.lower()])
        for name, version in _workflow_pins().items()
        if name.lower() in project and project[name.lower()] != version
    }
    assert not mismatches, (
        "the mypy job would type-check against versions the app does not ship "
        f"(package: workflow vs pyproject): {mismatches}"
    )


@pytest.mark.unit
def test_lint_workflow_pins_are_known_packages() -> None:
    """Anything pinned there is either a project dependency or declared tooling.

    Catches a pin for a package that has since been removed from
    ``pyproject.toml``, which the matching test above cannot see.
    """
    project = _project_pins()
    unknown = sorted(
        name
        for name in _workflow_pins()
        if name.lower() not in project and name.lower() not in _TOOLING_ONLY
    )
    assert not unknown, (
        f"pinned in the mypy job but neither a project dependency nor known "
        f"tooling: {unknown}. Add it to _TOOLING_ONLY if that is deliberate."
    )


def _langchain_core_lookup() -> str:
    """The Python one-liner the mypy job runs to read langchain-core's pin."""
    match = re.search(r'python -c "(.+?)"\)', _LINT_WORKFLOW.read_text())
    assert match, "the mypy job no longer looks langchain-core up in pyproject.toml"
    return match.group(1)


@pytest.mark.unit
def test_mypy_job_reads_langchain_core_from_pyproject() -> None:
    """The mypy job's lookup must find the langchain-core the project pins.

    Runs the job's own code against the real ``pyproject.toml``, so a change on
    either side that breaks it -- a loosened ``langchain-core>=`` spec, a moved
    dependency list, an edited one-liner -- fails here rather than only in CI.
    """
    result = subprocess.run(
        [sys.executable, "-c", _langchain_core_lookup()],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, (
        f"the mypy job's langchain-core lookup fails: {result.stderr.strip()}"
    )
    expected = f"langchain-core=={_project_pins()['langchain-core']}"
    assert result.stdout.strip() == expected


@pytest.mark.unit
def test_mypy_job_does_not_hardcode_langchain_core() -> None:
    """A literal pin would drift again: dependabot never edits the workflow."""
    assert "langchain-core" not in {name.lower() for name in _workflow_pins()}, (
        "langchain-core is pinned in lint.yaml again; read it from pyproject.toml"
    )
