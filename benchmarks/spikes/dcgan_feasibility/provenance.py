"""Path rendering for the records this spike commits.

``run_spike.py`` and ``verify.py`` write JSON artifacts that are checked into the
repository, so an absolute path in one of them bakes whoever ran the spike into a
committed file. Two kinds of path get in, and each needs its own treatment:

* paths this code constructs itself (``code_path``, ``gt_path``, ...) -- use
  :func:`rel`;
* paths inside text it merely captures -- tracebacks and subprocess stderr, which
  name the interpreter and ``site-packages`` -- use :func:`scrub`.

The recorded strings are provenance only; nothing reads them back, so rendering
them relative loses nothing. ``tests/test_scripts/test_no_absolute_home_paths.py``
guards the result.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

# An absolute path under someone's home: /Users/<name>/... or /home/<name>/...
_HOME_PATH = re.compile(r"(?:/Users|/home)/[^/\s:'\"]+/")


def rel(path: str | Path) -> str:
    """Render *path* relative to the repo root.

    A path outside the checkout keeps its shape but loses the home prefix, so a
    reference to a virtualenv stays readable without naming its owner.
    """
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return scrub(str(resolved))


def scrub(text: str) -> str:
    """Strip home-directory prefixes from captured output.

    The repo root is dropped and any other home prefix becomes ``<home>/``, which
    leaves the part of a traceback that carries the diagnosis -- the library, file
    and line -- intact.
    """
    return _HOME_PATH.sub("<home>/", text.replace(f"{REPO_ROOT}/", ""))
