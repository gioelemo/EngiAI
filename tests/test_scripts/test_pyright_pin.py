"""pyright runs at the same version in pre-commit and in ``linux-test``.

It runs twice on purpose: in pre-commit without the project's dependencies,
where third-party types are Unknown, and in ``linux-test`` with them, which is
the only place errors involving those types show up. Two pins of one tool
drift apart silently, and then one job reports what the other does not. Parsed
as text, like the other pin guards.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_PIN = re.compile(r"pyright@(\d+\.\d+\.\d+)")


def _pins(path: Path) -> set[str]:
    return set(_PIN.findall(path.read_text()))


@pytest.mark.unit
def test_pyright_pinned_once_and_identically() -> None:
    pre_commit = _pins(REPO_ROOT / ".pre-commit-config.yaml")
    workflow = _pins(REPO_ROOT / ".github" / "workflows" / "test.yml")

    assert len(pre_commit) == 1, f".pre-commit-config.yaml pins pyright {pre_commit}"
    assert workflow == pre_commit, (
        f"test.yml runs pyright {workflow}, pre-commit runs {pre_commit}"
    )
