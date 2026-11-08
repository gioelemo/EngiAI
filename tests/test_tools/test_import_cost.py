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
HEAVY = (
    "engibench",
    "torch",
    "seaborn",
    "trimesh",
    "scipy",
    "pandas",
    "datasets",
    "OCP",
    "skfem",
    # Pulls in IPython and sklearn: ~1.8 s on a Mac.
    "build123d",
)

# The Streamlit entry point reaches pdf_export through src.ui.settings, which is
# where trimesh and pyplot used to enter the app regardless of what src/tools
# did. matplotlib is deliberately absent from this set: it still arrives via
# another path, and pinning it here would assert something this PR does not fix.
UI_HEAVY = ("engibench", "torch", "trimesh", "scipy", "skimage", "seaborn")

# A minimal, reproducible environment. HOME is redirected so a cold matplotlib
# font cache cannot write into the developer's real one.
PROBE_ENV = {
    "PATH": "/usr/bin:/bin",
    "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'services'}",
    "SKIP_MCP": "true",
    "HOME": "/tmp",
}


def _run_probe(code: str) -> str:
    """Run ``code`` in a clean interpreter and return its ``HEAVY:`` line.

    The marker matters: a fresh HOME makes matplotlib print a font-cache notice,
    and any import can warn on stdout. Keying on the marker means the assertion
    reads the answer rather than the noise.

    ``check=False`` on purpose -- with ``check=True`` a failing probe raises
    CalledProcessError carrying no stderr, so the diagnostics below would be
    formatted into a message that never runs.
    """
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env=PROBE_ENV,
        check=False,
    )
    assert proc.returncode == 0, (
        f"probe exited {proc.returncode}\n--- stdout ---\n{proc.stdout}\n"
        f"--- stderr ---\n{proc.stderr}"
    )
    marked = [ln for ln in proc.stdout.splitlines() if ln.startswith("HEAVY:")]
    assert marked, (
        f"probe produced no HEAVY: line\n--- stdout ---\n{proc.stdout}\n"
        f"--- stderr ---\n{proc.stderr}"
    )
    return marked[-1]


def _heavy_after_importing(module: str, heavy: tuple[str, ...] = HEAVY) -> set[str]:
    """Which of ``heavy`` end up in sys.modules after importing ``module``."""
    code = (
        f"import importlib, sys; importlib.import_module({module!r}); "
        "print('HEAVY:' + ','.join(sorted("
        f"{{m.split('.')[0] for m in sys.modules}} & set({list(heavy)!r}))))"
    )
    line = _run_probe(code)
    return {name for name in line.removeprefix("HEAVY:").split(",") if name}


@pytest.mark.unit
@pytest.mark.parametrize(
    "module",
    [
        "src.agents.supervisor_agent",
        "src.tools",
        "src.tools.problems",
        "src.utils.prompts",
        # The builder imports build123d and OCP inside its functions only.
        "src.cad.builder",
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


@pytest.mark.unit
def test_streamlit_ui_import_does_not_pull_heavy_dependencies() -> None:
    """The Streamlit startup path must stay free of the ML/mesh stack.

    src.ui.settings imports src.ui.pdf_export, which imported trimesh and
    matplotlib.pyplot at module level -- about 0.8 s and ~950 modules on every
    app start, for a PDF renderer most sessions never invoke.
    """
    assert _heavy_after_importing("src.ui.settings", UI_HEAVY) == set()


@pytest.mark.unit
def test_membership_test_does_not_import_engibench() -> None:
    """``"beams2d" in PROBLEM_CLASSES`` must not resolve the class.

    Mapping.__contains__ is implemented as ``try: self[key]``, so without the
    explicit override a membership test would import engibench. src/tools/
    engibench.py asks exactly this question before every lookup. An import-graph
    assertion cannot see this -- it is a runtime-only property -- so it needs its
    own probe.
    """
    line = _run_probe(
        "import sys; from src.tools.problems import PROBLEM_CLASSES; "
        "assert 'beams2d' in PROBLEM_CLASSES; assert 'nope' not in PROBLEM_CLASSES; "
        "print('HEAVY:' + ('engibench' if 'engibench' in sys.modules else ''))"
    )
    assert line == "HEAVY:", "a membership test imported engibench"


@pytest.mark.unit
def test_unknown_problem_id_does_not_import_engibench() -> None:
    """A bad lookup must raise KeyError without paying for the import."""
    line = _run_probe(
        "import sys; from src.tools.problems import PROBLEM_CLASSES; "
        "\ntry:\n    PROBLEM_CLASSES['nope']\nexcept KeyError:\n    pass\n"
        "else:\n    raise AssertionError('expected KeyError')\n"
        "print('HEAVY:' + ('engibench' if 'engibench' in sys.modules else ''))"
    )
    assert line == "HEAVY:", "an invalid problem id imported engibench"


@pytest.mark.unit
def test_eval_harness_keeps_its_manifest_fail_fast() -> None:
    """The harness must still import contract_validator at startup.

    contract_validator raises if PROBLEM_MANIFEST/ALGORITHM_MANIFEST is missing
    its default entry -- how a degraded engibench install is caught before a run
    rather than during scoring. It used to arrive transitively through
    src.tools.training_code_gen, which now imports benchmarks.shared lazily, so
    evaluate_agent.py imports it explicitly.

    That import exists only for its side effect and carries ``# noqa: F401``,
    which puts it one "remove unused imports" sweep away from vanishing -- and
    the thing it protects is silent. Hence this test.
    """
    line = _run_probe(
        "import sys; import benchmarks.evaluations.evaluate_agent; "
        "print('HEAVY:' + ('ok' if "
        "'benchmarks.shared.contract_validator' in sys.modules else 'MISSING'))"
    )
    assert line == "HEAVY:ok", (
        "benchmarks/evaluations/evaluate_agent.py no longer imports "
        "benchmarks.shared.contract_validator, so a degraded engibench install "
        "will not be caught until it corrupts a scored run"
    )
