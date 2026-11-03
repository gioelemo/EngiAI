"""``setup_engiopt_remote.sh`` falls back to the same commits ``pyproject.toml`` pins.

The script reads both pins from ``pyproject.toml`` and only uses its hardcoded
commits when it cannot, e.g. when copied to the cluster on its own. The
engibench fallback was bumped with the pin and the engiopt one was not, so a
standalone run checked out an engiopt that no longer matched the evaluation
layer. Parsed as text, like the other pin guards.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "setup_engiopt_remote.sh"
PYPROJECT = REPO_ROOT / "pyproject.toml"


def _pyproject_pin(repo: str) -> str:
    match = re.search(rf"{repo}\.git@([0-9a-f]{{40}})", PYPROJECT.read_text())
    assert match, f"no {repo} pin in pyproject.toml"
    return match.group(1)


def _script_fallback(var: str) -> str:
    match = re.search(rf'{var}="\$\{{{var}:-([0-9a-f]{{40}})\}}"', SCRIPT.read_text())
    assert match, f"no hardcoded {var} fallback in {SCRIPT.name}"
    return match.group(1)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("repo", "var"),
    [("EngiBench", "ENGIBENCH_COMMIT"), ("EngiOpt", "ENGIOPT_COMMIT")],
)
def test_script_fallback_matches_pyproject_pin(repo, var):
    assert _script_fallback(var) == _pyproject_pin(repo)
