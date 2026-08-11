"""Every ``--problem`` CLI must be constrained by the problem registry.

``benchmarks/shared/problem_registry.py`` is the single source of truth for which
problems exist, and the documented contract is that adding an entry to ``PROBLEMS``
auto-exposes it everywhere. That only holds if each CLI actually derives its
``choices`` from the registry. Seven of them did not: they took ``--problem`` as a
free string, so a typo became a confusing downstream failure -- an empty results
glob, a ``KeyError`` deep in a scorer, or a silently-wrong output path -- instead of
argparse rejecting it up front with the valid list.

This walks the argparse declarations rather than the runtime parsers, because most
of these scripts build their parser inside ``main()`` behind heavyweight imports.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SEARCH_DIRS = ("benchmarks", "scripts", "src")
_SKIP_PARTS = {".venv", "node_modules", "__pycache__", "build", ".git"}


def _problem_arguments() -> list[tuple[Path, int, bool]]:
    """Return (path, lineno, has_choices) for every ``add_argument("--problem", ...)``."""
    found: list[tuple[Path, int, bool]] = []
    for directory in _SEARCH_DIRS:
        for path in sorted((_ROOT / directory).rglob("*.py")):
            if _SKIP_PARTS & set(path.parts):
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError):  # pragma: no cover - defensive
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if not (
                    isinstance(func, ast.Attribute) and func.attr == "add_argument"
                ):
                    continue
                if not node.args:
                    continue
                first = node.args[0]
                if not (isinstance(first, ast.Constant) and first.value == "--problem"):
                    continue
                has_choices = any(kw.arg == "choices" for kw in node.keywords)
                found.append((path.relative_to(_ROOT), node.lineno, has_choices))
    return found


@pytest.mark.unit
def test_the_scan_finds_the_known_cli_surface():
    """Guard the guard: an ast change that matched nothing would pass vacuously."""
    assert len(_problem_arguments()) >= 10


@pytest.mark.unit
def test_every_problem_argument_declares_choices():
    """A ``--problem`` without ``choices`` silently accepts unregistered names."""
    bare = [f"{path}:{line}" for path, line, ok in _problem_arguments() if not ok]
    assert not bare, (
        "these --problem arguments accept any string; pass "
        "choices=list_problems() so the registry stays the single source of "
        "truth:\n  " + "\n  ".join(bare)
    )
