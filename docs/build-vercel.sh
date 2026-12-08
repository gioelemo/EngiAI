#!/usr/bin/env bash
# Build the documentation on a host whose Python we do not control.
#
# This exists because two things went wrong on Vercel that a bare command in
# `vercel.json` could neither express nor diagnose:
#
#   1. The build image's Python is uv-managed and marked externally managed
#      (PEP 668), so `pip install` is refused outright.
#   2. `python -m venv` on such an interpreter can produce a virtualenv whose
#      pip then fails to install anything useful -- and the symptom is a bare
#      `runpy` traceback from `python -m sphinx` several steps later, which
#      says nothing about the cause.
#
# So: prefer uv, which that image demonstrably has and which does not need pip
# inside the target environment at all; fall back to venv + pip anywhere else.
# Then assert the toolchain is actually importable *before* building, so a
# failed install reports itself rather than surfacing as a confusing traceback.
set -euo pipefail

# Sphinx calls `locale.setlocale(locale.LC_ALL, "")` on startup, which resolves
# LANG/LC_ALL from the environment and raises `locale.Error: unsupported locale
# setting` if the image does not carry that locale's data. Vercel's build
# container sets one its uv-managed Python cannot provide. C.UTF-8 is part of
# glibc and needs no locale generation, so pin it rather than inherit.
# Output is unaffected: Sphinx reads and writes UTF-8 explicitly, and this was
# checked by diffing a full build against one built under the host locale.
export LC_ALL=C.UTF-8
export LANG=C.UTF-8

# Run uv without the project's [tool.uv] settings. Its required-version, which
# uv.lock needs, refuses the older uv on Vercel's build image outright: every
# uv command run in the repository fails before doing anything. The docs
# install docs/requirements.txt, not the lock, so none of those settings apply.
export UV_NO_CONFIG=1

VENV=".venv"
REQS="docs/requirements.txt"

# Build with the project's Python, not whatever is newest on the image. Left to
# choose, uv took CPython 3.15 once Vercel's image shipped it (Dec 2026), and
# orjson 3.13.0, pulled in by langchain-core through langsmith, has no 3.15
# wheel yet: uv fell back to compiling it, which needs rustc 1.95 against the
# image's 1.92, and every deployment failed before Sphinx ran. uv downloads this
# version if the image lacks it. Keep it equal to requires-python's lower bound,
# which tests/test_scripts/test_lockfile.py checks.
PYTHON_VERSION="3.13"

if command -v uv >/dev/null 2>&1; then
    echo "--> uv found; creating $VENV with Python $PYTHON_VERSION"
    uv venv --python "$PYTHON_VERSION" "$VENV"
    uv pip install --python "$VENV/bin/python" -r "$REQS"
else
    PYBIN="$(command -v "python$PYTHON_VERSION" || command -v python3)"
    echo "--> no uv; falling back to $PYBIN -m venv"
    "$PYBIN" -m venv "$VENV"
    "$VENV/bin/python" -m pip install --upgrade pip --quiet
    "$VENV/bin/python" -m pip install -r "$REQS"
fi

PY="$VENV/bin/python"

# Fail here, loudly, rather than inside sphinx.
echo "--> python: $("$PY" -V 2>&1)"
if ! "$PY" -c 'import sphinx' 2>/dev/null; then
    echo "ERROR: sphinx is not importable from $PY -- the install above did not land." >&2
    echo "Installed packages:" >&2
    "$PY" -m pip list 2>&1 | head -40 >&2 || echo "  (pip itself is unavailable in $VENV)" >&2
    exit 1
fi
echo "--> sphinx: $("$PY" -c 'import sphinx; print(sphinx.__version__)')"

"$PY" docs/generate_api_docs.py
# -d keeps the doctree cache out of the published directory. Without it Sphinx
# writes it to docs/build/dirhtml/.doctrees, which is 5.4 MB of pickles -- a
# third of the deploy -- served publicly at /.doctrees/. `make docs` avoids this
# already because `sphinx-build -M` separates the two by default.
"$PY" -m sphinx -b dirhtml -W -d docs/build/doctrees docs/source docs/build/dirhtml
