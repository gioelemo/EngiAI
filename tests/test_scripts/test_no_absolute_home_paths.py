"""Guards that no tracked file hard-codes somebody's home directory.

The repository is being prepared for public release, and 185 absolute paths had
accumulated across 12 tracked files. They arrived two ways, and only one of them
was a mistake anyone would notice:

* ``assets/make_training_code_flow.py`` hard-coded its own output directory, so
  the figure script ran on exactly one machine; and
* the committed records under ``benchmarks/spikes/dcgan_feasibility/agent_outputs/``
  recorded ``str(code_path)`` and raw ``traceback.format_exc()``, which name the
  author's checkout and virtualenv. Those are written by
  ``run_spike.py``/``verify.py`` and never read back, so the absolute prefix
  carried no information at all.

Rewriting the artifacts alone would not hold: re-running the spike regenerates
them. ``benchmarks/spikes/dcgan_feasibility/provenance.py`` now renders the paths,
and this test is what keeps a future writer from bypassing it.

Scoped to ``git ls-files`` deliberately -- what ships is what git tracks, and the
untracked trees (``outputs/``, ``paper_data/``) hold paths and credentials that are
never published and would make this test unrunnable locally.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]

# An absolute path into someone's home. The trailing slash matters: it is what
# separates a real path from a shell expression like "/Users/$SERVICE_USER",
# which `scripts/install_hpc_broker_macos.sh` passes to `dscl` correctly.
_HOME_PATH = re.compile(r"(?:/Users|/home)/(?P<name>[^/\s:'\"]+)/")

# Names that are not a developer's machine. Each is either a documented
# placeholder, a container's own home, or a test fixture:
#   mmoreuser -- the MMORE image's internal user; `/home/mmoreuser/.cache` is a
#                bind-mount target inside the container, not a host path
#   your-user -- `docs/source/deployment.md`, a systemd unit template
#   me        -- `macos-app/EngiAITests/EngiAITests.swift` shell-quoting fixture
#   user      -- `tests/test_tools/test_hpc.py`, a mocked remote directory
#   YourName  -- `docs/source/paper_import_guide.md`, a documented example
#   ideal-lab -- `.env.example`, the shared lab account the deployment uses
_PLACEHOLDERS = {"mmoreuser", "your-user", "me", "user", "YourName", "ideal-lab"}

# This file quotes the placeholders above as literals, so it would flag itself --
# the same trap that made the first version of `test_workflow_job_split` exclude
# itself from its own guard.
_SELF = Path(__file__).relative_to(_ROOT).as_posix()


def _tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [f for f in out.split("\0") if f and f != _SELF]


def _offenders() -> list[tuple[str, int, str]]:
    """Every ``(file, line number, matched name)`` that names a real home."""
    found = []
    for rel in _tracked_files():
        try:
            text = (_ROOT / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue  # binary, submodule, or a symlink into one
        if "/Users/" not in text and "/home/" not in text:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for m in _HOME_PATH.finditer(line):
                name = m.group("name")
                if name in _PLACEHOLDERS or name.startswith(("$", "{", "<", "%")):
                    continue
                found.append((rel, lineno, name))
    return found


@pytest.mark.unit
def test_no_tracked_file_hardcodes_a_home_directory() -> None:
    offenders = _offenders()
    assert not offenders, "absolute home paths in tracked files:\n" + "\n".join(
        f"  {f}:{n}  ->  {name}" for f, n, name in offenders
    )


@pytest.mark.unit
def test_the_guard_would_catch_a_regression() -> None:
    """The allowlist must not be so broad that it stops catching anything."""
    assert _HOME_PATH.search("/Users/someone/Desktop/repo/file.py")
    assert _HOME_PATH.search("/home/someone/repo/file.py")
    # ...while the forms the repo legitimately contains stay quiet.
    assert _HOME_PATH.search('"/Users/$SERVICE_USER"') is None
    scrubbed = "<home>/miniforge3/envs/x/lib/python3.13/site-packages/torch/nn.py"
    assert _HOME_PATH.search(scrubbed) is None
