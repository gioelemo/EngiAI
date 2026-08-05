"""Guard the agent-stack import graph against heavy-dependency regressions.

These run in a subprocess: by the time pytest imports this file, the whole
session already has torch/engibench loaded, so an in-process assertion on
``sys.modules`` would be meaningless.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

# Modules that must not be pulled in just by importing an agent.
HEAVY = ("engibench", "torch", "seaborn", "trimesh", "scipy", "pandas", "datasets")

# The marker keeps us from mistaking a stray warning on stdout for the answer.
PROBE = (
    "import importlib, sys; importlib.import_module({mod!r}); "
    "print('HEAVY:' + ','.join(sorted("
    "{{m.split('.')[0] for m in sys.modules}} & set({heavy!r}))))"
)


def _heavy_after_importing(module: str) -> set[str]:
    proc = subprocess.run(
        [sys.executable, "-c", PROBE.format(mod=module, heavy=list(HEAVY))],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'services'}",
            "SKIP_MCP": "true",
            "HOME": "/tmp",
        },
        check=True,
    )
    marked = [ln for ln in proc.stdout.splitlines() if ln.startswith("HEAVY:")]
    assert marked, f"probe produced no result line:\n{proc.stdout}\n{proc.stderr}"
    return {name for name in marked[-1].removeprefix("HEAVY:").split(",") if name}


@pytest.mark.unit
@pytest.mark.parametrize(
    "module",
    [
        "src.agents.supervisor_agent",
        "src.tools",
        "src.tools.problems",
        "src.utils.prompts",
    ],
)
def test_import_does_not_pull_heavy_dependencies(module: str) -> None:
    """Importing the agent stack must not import engibench/torch/trimesh/...

    If this fails, someone added a module-level ``import torch`` (or an eager
    engibench problem class, or trimesh) back onto the agent startup path. That
    costs ~2 s on every Streamlit process start and every eval-harness trial.
    Move the import inside the function that needs it (``# noqa: PLC0415``) or
    behind ``if TYPE_CHECKING:``.
    """
    assert _heavy_after_importing(module) == set()


# The Streamlit entry point reaches pdf_export through src.ui.settings, which is
# where trimesh and pyplot used to enter the app regardless of what src/tools
# did. matplotlib is deliberately absent from this set: it still arrives via
# another path, and pinning it here would assert something this PR does not fix.
UI_HEAVY = ("engibench", "torch", "trimesh", "scipy", "skimage", "seaborn")


@pytest.mark.unit
def test_streamlit_ui_import_does_not_pull_heavy_dependencies() -> None:
    """The Streamlit startup path must stay free of the ML/mesh stack.

    src.ui.settings imports src.ui.pdf_export, which imported trimesh and
    matplotlib.pyplot at module level -- about 0.8 s and ~950 modules on every
    app start, for a PDF renderer most sessions never invoke.
    """
    probe = (
        "import importlib, sys; importlib.import_module('src.ui.settings'); "
        "print('HEAVY:' + ','.join(sorted("
        f"{{m.split('.')[0] for m in sys.modules}} & set({list(UI_HEAVY)!r}))))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'services'}",
            "SKIP_MCP": "true",
            "HOME": "/tmp",
        },
        check=True,
    )
    marked = [ln for ln in proc.stdout.splitlines() if ln.startswith("HEAVY:")]
    assert marked, f"probe produced no result line:\n{proc.stdout}\n{proc.stderr}"
    found = {name for name in marked[-1].removeprefix("HEAVY:").split(",") if name}
    assert found == set()


@pytest.mark.unit
def test_membership_test_does_not_import_engibench() -> None:
    """``"beams2d" in PROBLEM_CLASSES`` must not resolve the class.

    Mapping.__contains__ is implemented as ``try: self[key]``, so without the
    explicit override a membership test would import engibench. src/tools/
    engibench.py asks exactly this question before every lookup. An import-graph
    assertion cannot see this -- it is a runtime-only property -- so it needs its
    own probe.
    """
    probe = (
        "import sys; from src.tools.problems import PROBLEM_CLASSES; "
        "assert 'beams2d' in PROBLEM_CLASSES; assert 'nope' not in PROBLEM_CLASSES; "
        "print('HEAVY:' + ('engibench' if 'engibench' in sys.modules else ''))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'services'}",
            "SKIP_MCP": "true",
            "HOME": "/tmp",
        },
        check=True,
    )
    marked = [ln for ln in proc.stdout.splitlines() if ln.startswith("HEAVY:")]
    assert marked, f"probe produced no result line:\n{proc.stdout}\n{proc.stderr}"
    assert marked[-1] == "HEAVY:", "a membership test imported engibench"
