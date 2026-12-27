"""The `cad` extra's OpenCascade and build123d must reach every place that runs them.

It is an optional extra, so nothing fails loudly when a place forgets it: the
engineering agent quietly stops offering the STEP export, and the tests of it
and of the part builder skip.
These pin the three places that must install it, and the one system library
its import needs on the slim image.
"""

from __future__ import annotations

import importlib
import os
import re
import tomllib
from importlib.util import find_spec
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _pyproject() -> dict:
    return tomllib.loads((REPO / "pyproject.toml").read_text())


@pytest.mark.unit
def test_the_extra_pins_the_build_without_vtk() -> None:
    """Plain cadquery-ocp pins vtk and adds ~140 MB; OCP's API moves between releases.

    build123d 0.14 accepts only OCP 8.0.x, so a bump of either needs the other's
    range checked, and the builder's geometry tests rerun. 0.15 is not a bump:
    it moved onto nanocct, and the repo's own OCP calls refuse its shapes.
    """
    assert _pyproject()["project"]["optional-dependencies"]["cad"] == [
        "cadquery-ocp-novtk==8.0.1.2.0",
        "build123d==0.14.0",
    ]


@pytest.mark.unit
def test_ci_and_local_installs_include_the_extra() -> None:
    """CI installs every extra from the lock; `make install` is the local install."""
    extras = re.search(
        r"engiai\[([^\]]+)\]",
        _pyproject()["project"]["optional-dependencies"]["all"][0],
    )
    assert extras is not None
    assert "cad" in extras.group(1).split(",")
    action = (
        REPO / ".github" / "actions" / "install-locked" / "action.yml"
    ).read_text()
    assert "--all-extras" in action
    makefile = (REPO / "Makefile").read_text()
    install = re.search(r"^install:.*\n\t(.+)$", makefile, re.MULTILINE)
    assert install is not None
    assert "--extra cad" in install.group(1)


@pytest.mark.unit
def test_the_chatbot_image_installs_the_extra_and_libgl() -> None:
    """`import OCP` fails with "libGL.so.1: cannot open shared object file" without it."""
    dockerfile = (REPO / "Dockerfile").read_text()
    assert re.search(r"^RUN uv export --frozen .*--extra cad", dockerfile, re.MULTILINE)
    assert re.search(r"^\s+libgl1 \\$", dockerfile, re.MULTILINE)


@pytest.mark.unit
@pytest.mark.skipif(os.getenv("CI") != "true", reason="checks the CI install")
def test_opencascade_imports_in_ci() -> None:
    """Without it the STEP tests skip, and coverage quietly loses them.

    An import, not ``find_spec``: the package can be installed and still fail to
    load, for want of libGL, which ``importorskip`` would also turn into a skip.
    """
    assert find_spec("OCP") is not None
    importlib.import_module("OCP.STEPControl")


@pytest.mark.unit
@pytest.mark.skipif(os.getenv("CI") != "true", reason="checks the CI install")
def test_build123d_imports_in_ci() -> None:
    """Without it the part builder's tests skip, and nothing else would notice."""
    importlib.import_module("build123d")
