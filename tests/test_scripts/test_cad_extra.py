"""The STEP export's OpenCascade must reach every place that runs it.

It is an optional extra (`cad`), so nothing fails loudly when a place forgets
it: the engineering agent quietly stops offering the tool, and its tests skip.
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
    """Plain cadquery-ocp pins vtk and adds ~140 MB; OCP's API moves between releases."""
    assert _pyproject()["project"]["optional-dependencies"]["cad"] == [
        "cadquery-ocp-novtk==8.0.1.1.0"
    ]


@pytest.mark.unit
def test_ci_and_local_installs_include_the_extra() -> None:
    """CI installs [all]; `make install` is the local install."""
    extras = re.search(
        r"engiai\[([^\]]+)\]",
        _pyproject()["project"]["optional-dependencies"]["all"][0],
    )
    assert extras is not None
    assert "cad" in extras.group(1).split(",")
    assert 'pip install -e ".[dev,test,cad]"' in (REPO / "Makefile").read_text()


@pytest.mark.unit
def test_the_chatbot_image_installs_the_extra_and_libgl() -> None:
    """`import OCP` fails with "libGL.so.1: cannot open shared object file" without it."""
    dockerfile = (REPO / "Dockerfile").read_text()
    assert 'pip3 install --no-cache-dir ".[cad]"' in dockerfile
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
