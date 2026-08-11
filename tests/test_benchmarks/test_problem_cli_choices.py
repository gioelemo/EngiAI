"""Every ``--problem`` CLI must be constrained by the problem registry.

``benchmarks/shared/problem_registry.py`` is the single source of truth for which
problems exist, and the documented contract is that adding an entry to ``PROBLEMS``
auto-exposes it everywhere. That only holds if each CLI actually derives its
``choices`` from the registry. Eight of them did not: they took ``--problem`` as a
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


#: Every file that declares a ``--problem`` argument today. Named rather than
#: counted: a bare ``>= N`` bound silently decays into a no-op as CLIs are
#: retired, so a scan that stopped matching would still "pass". Adding a new CLI
#: does not need to touch this list -- the choices test below covers it -- but
#: removing or renaming one should be a deliberate edit here.
_KNOWN_PROBLEM_CLIS = frozenset(
    {
        "benchmarks/evaluations/compute_global_metrics.py",
        "benchmarks/evaluations/compute_hpc_metrics.py",
        "benchmarks/evaluations/evaluate_agent.py",
        "benchmarks/evaluations/extract_data.py",
        "benchmarks/evaluations/gen_raw_scores.py",
        "benchmarks/evaluations/generate_latex_table.py",
        "benchmarks/evaluations/plots/plot_rag_evaluation.py",
        "benchmarks/evaluations/plots/run_all.py",
        "benchmarks/evaluations/run_full_benchmark.py",
        "benchmarks/evaluations/stats/workflow_stats.py",
        "benchmarks/shared/contract_validator.py",
        "benchmarks/shared/explore_dataset.py",
        "scripts/extract_novel_designs.py",
        "scripts/harvest_trained_scripts.py",
    }
)


@pytest.mark.unit
def test_the_scan_still_finds_every_known_cli():
    """Guard the guard: an ast change that matched nothing would pass vacuously."""
    found = {path.as_posix() for path, _, _ in _problem_arguments()}
    missing = sorted(_KNOWN_PROBLEM_CLIS - found)
    assert not missing, (
        "the ast scan no longer finds --problem in these files. If they were "
        "renamed or retired, update _KNOWN_PROBLEM_CLIS; otherwise the scan "
        "itself has broken and this suite is no longer checking anything:\n  "
        + "\n  ".join(missing)
    )


@pytest.mark.unit
def test_every_problem_argument_declares_choices():
    """A ``--problem`` without ``choices`` silently accepts unregistered names.

    Note there are two distinct registries in play. Most CLIs select a benchmark
    problem and should use ``list_problems()``; ``contract_validator.py`` selects
    an *engibench* problem id and correctly uses ``sorted(PROBLEM_MANIFEST)``.
    This test only requires that some ``choices`` is declared, which is the right
    leniency -- it is the presence of the constraint that matters, not its source.
    """
    bare = [f"{path}:{line}" for path, line, ok in _problem_arguments() if not ok]
    assert not bare, (
        "these --problem arguments accept any string; constrain them against "
        "whichever registry they select from -- choices=list_problems() for "
        "benchmark problems, sorted(PROBLEM_MANIFEST) for engibench problem "
        "ids:\n  " + "\n  ".join(bare)
    )
