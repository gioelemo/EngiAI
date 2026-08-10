"""Structural invariants for the Makefile.

Every target is phony and every target is documented, so ``make help`` is a
complete listing. Both properties had drifted before: fourteen targets were
missing from ``.PHONY`` and three docs targets had no ``## `` comment, which
hid ``make docs`` -- the primary docs command -- from ``make help`` entirely.

The drift came from ``.PHONY`` being spread over five declarations, so a target
added in one place never reached the others. It is now a single block, and
these tests keep it that way.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_MAKEFILE = Path(__file__).resolve().parents[2] / "Makefile"
_TARGET_RE = re.compile(r"^([a-zA-Z0-9][a-zA-Z0-9_.-]*)\s*:(?!=)")


def _parse() -> tuple[dict[str, bool], set[str]]:
    """Return ({target: has_help_comment}, phony_names)."""
    # Join backslash continuations so a multi-line .PHONY parses as one entry.
    text = _MAKEFILE.read_text().replace("\\\n", " ")
    targets: dict[str, bool] = {}
    phony: set[str] = set()
    for line in text.splitlines():
        if line.startswith(".PHONY:"):
            phony.update(line.split(":", 1)[1].split())
            continue
        match = _TARGET_RE.match(line)
        if match:
            targets[match.group(1)] = "## " in line
    return targets, phony


@pytest.mark.unit
def test_every_target_is_declared_phony() -> None:
    targets, phony = _parse()
    assert targets, "no targets parsed -- the Makefile or this parser changed"
    missing = sorted(set(targets) - phony)
    assert not missing, f"targets missing from .PHONY: {', '.join(missing)}"


@pytest.mark.unit
def test_no_stale_phony_entries() -> None:
    """A .PHONY name with no target is a leftover from a deleted recipe."""
    targets, phony = _parse()
    stale = sorted(phony - set(targets))
    assert not stale, f".PHONY names with no target: {', '.join(stale)}"


@pytest.mark.unit
def test_every_target_appears_in_make_help() -> None:
    """``make help`` greps for '## ', so an undocumented target is invisible."""
    targets, _ = _parse()
    undocumented = sorted(name for name, has_help in targets.items() if not has_help)
    assert not undocumented, (
        f"targets with no '## ' help comment: {', '.join(undocumented)}"
    )


@pytest.mark.unit
def test_phony_is_declared_once() -> None:
    """Keep .PHONY a single block.

    Splitting it back into per-target declarations is what let the two
    invariants above drift in the first place.
    """
    declarations = [
        line
        for line in _MAKEFILE.read_text().splitlines()
        if line.startswith(".PHONY:")
    ]
    assert len(declarations) == 1, (
        f"expected one .PHONY declaration, found {len(declarations)}"
    )
