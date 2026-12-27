"""A tool that catches every exception must leave the traceback in the log.

The agent tools end in ``except Exception as e: return {"success": False,
"error": str(e)}``, because the model must get an answer. Until this test, most
of them logged nothing, so a bug in our own code (a ``TypeError``, say) reached
the model as one line of text and left no trace for a developer.

Every broad handler in ``src/tools`` must log or re-raise. The few that do
neither on purpose are listed below with the reason.
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from unittest.mock import patch

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "src" / "tools"

_LOG_METHODS = {"exception", "critical", "error", "warning", "info", "debug"}

# (file, function): why a silent broad handler is right there.
SILENT_ON_PURPOSE = {
    ("connection.py", "<module>"): "the command-line entry point prints and exits",
    ("search.py", "search_duckduckgo"): "_search_error logs it",
    ("search.py", "search_tavily"): "_search_error logs it",
    ("training_code_gen.py", "_check_family_and_forward"): (
        "runs the model's own candidate code; its failure is the check's result"
    ),
    ("training_code_gen.py", "validate_training_script"): (
        "runs the model's own candidate code; its failure is the check's result"
    ),
    ("training_code_hpc.py", "validate_slurm_script"): (
        "sbatch --test-only failing is the validation's result"
    ),
    ("engiopt.py", "_model_n_conds"): "falls back to counting the declared fields",
}


def _silent_broad_handlers() -> set[tuple[str, str]]:
    found = set()
    for path in sorted(TOOLS.rglob("*.py")):
        tree = ast.parse(path.read_text())
        functions = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        ]
        for handler in ast.walk(tree):
            if not isinstance(handler, ast.ExceptHandler):
                continue
            caught = handler.type
            if not (isinstance(caught, ast.Name) and caught.id == "Exception"):
                continue
            handled = any(
                isinstance(node, ast.Raise)
                or (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in _LOG_METHODS
                )
                for node in ast.walk(handler)
            )
            if handled:
                continue
            inside = [
                f
                for f in functions
                if f.lineno <= handler.lineno <= (f.end_lineno or f.lineno)
            ]
            name = (
                min(inside, key=lambda f: (f.end_lineno or 0) - f.lineno).name
                if inside
                else "<module>"
            )
            found.add((path.name, name))
    return found


@pytest.mark.unit
def test_every_broad_handler_in_the_tools_logs_or_reraises():
    silent = _silent_broad_handlers()

    assert silent - set(SILENT_ON_PURPOSE) == set(), (
        "these handlers catch Exception and neither log nor re-raise: add "
        'logger.exception("<tool> failed") before the return'
    )
    assert set(SILENT_ON_PURPOSE) - silent == set(), (
        "these are listed as silent on purpose but no longer are: remove them"
    )


@pytest.mark.unit
def test_a_bug_inside_a_tool_reaches_the_log_with_its_traceback(caplog):
    """The model still gets its error dict; the developer gets the traceback."""
    from src.tools import engibench

    def broken(*_args, **_kwargs):
        return 1 / 0

    with (
        patch.object(engibench, "_make_problem", broken),
        caplog.at_level(logging.ERROR, logger="src.tools.engibench"),
    ):
        result = engibench.create_problem.invoke({"problem_type": "beams2d"})

    assert result["success"] is False
    assert "division by zero" in result["error"]
    [record] = [r for r in caplog.records if r.name == "src.tools.engibench"]
    assert record.getMessage() == "create_problem failed"
    assert record.exc_info is not None
    assert record.exc_info[0] is ZeroDivisionError
