"""Parametric CAD: parts described as a spec of named dimensions and features.

A part is never code. The CAD agent writes a spec (``spec.PartSpec``): named
parameters, which may be derived from one another through a small arithmetic
language (``expressions``), and an ordered list of features (bodies, cuts,
holes, fillets). Our own builder turns that into geometry, so nothing a model
writes is ever executed, and every dimension is something a person can edit.

This package imports nothing heavy at module level: build123d pulls in
IPython, sklearn and more, and is imported inside the builder's functions.
"""

from __future__ import annotations

from importlib.util import find_spec


def cad_modeling_available() -> bool:
    """Whether build123d and OpenCascade (the ``cad`` extra) are installed to build parts."""
    return find_spec("build123d") is not None and find_spec("OCP") is not None


def cad_agent_enabled() -> bool:
    """Whether the chat offers the CAD agent: never in a benchmark run (EVAL_MODE)."""
    from config import config  # noqa: PLC0415

    return config.cad_tools_enabled and cad_modeling_available()
