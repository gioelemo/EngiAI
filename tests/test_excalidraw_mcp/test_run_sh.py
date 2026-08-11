"""Guards on run.sh's handoff to server.py.

``tests/test_prusa_mcp/test_run_sh.py`` exists because that handoff has broken
before; this file is the canvas equivalent, added after `make run-canvas-mcp`
shipped unable to start at all.
"""

import re
import subprocess
from pathlib import Path

import pytest

RUN_SH = Path(__file__).resolve().parents[2] / "services/excalidraw_mcp_server/run.sh"
SCRIPT = RUN_SH.read_text()


@pytest.mark.unit
def test_run_sh_is_executable():
    assert RUN_SH.stat().st_mode & 0o111, "run.sh must be executable"


@pytest.mark.unit
def test_pythonpath_is_exported():
    """Without this the entry point cannot import its own package.

    run_server.py is invoked by path, which puts *its own directory* on
    sys.path rather than the cwd -- so `import excalidraw_mcp_server` fails with
    ModuleNotFoundError. Docker gets this from ENV PYTHONPATH=/app; locally
    run.sh is the only thing that can set it. This is the exact bug that made
    `make run-canvas-mcp` unusable on first release.
    """
    assert re.search(r"^export PYTHONPATH=", SCRIPT, re.MULTILINE), (
        "run.sh must export PYTHONPATH or run_server.py cannot import its package"
    )


@pytest.mark.unit
@pytest.mark.parametrize("var", ["CANVAS_MCP_HOST", "CANVAS_MCP_PORT"])
def test_host_and_port_are_exported_not_just_set(var):
    """main() takes no arguments and reads these from the environment.

    Setting them without exporting leaves the server on its own fallback while
    the banner advertises something else -- the bug the Prusa script carries a
    comment about.
    """
    assert re.search(rf"^export {var}=", SCRIPT, re.MULTILINE)


@pytest.mark.unit
def test_default_port_matches_everything_else():
    """8766 is what the Dockerfile, compose and server.py all use."""
    assert re.search(r'export CANVAS_MCP_PORT="\$\{CANVAS_MCP_PORT:-8766\}"', SCRIPT)


@pytest.mark.unit
def test_it_loads_the_repo_root_env_file():
    """The CANVAS_* variables are documented in the repo-root .env.example.

    The Prusa script cds to services/ and so reads services/.env; copying that
    verbatim here would silently ignore every documented setting.
    """
    assert 'REPO_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"' in SCRIPT
    assert 'cd "$REPO_ROOT"' in SCRIPT


@pytest.mark.unit
def test_run_sh_is_valid_bash():
    result = subprocess.run(
        ["bash", "-n", str(RUN_SH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
