"""Tests for benchmarks/shared/novelty.py (structural code-novelty)."""

from __future__ import annotations

import ast

import pytest

from benchmarks.shared.novelty import code_novelty

_REF = "class A:\n    def m(self):\n        return 1\n"

_AUTOJUNK_THRESHOLD = 200  # difflib marks "popular" tokens as junk above this length


@pytest.mark.unit
def test_identical_source_is_not_novel():
    assert code_novelty(_REF, [_REF]) == pytest.approx(0.0)


@pytest.mark.unit
def test_identical_large_source_is_not_novel():
    """Regression for difflib autojunk: a full-size script (>200 AST nodes)
    identical to the reference must score 0.0, not be inflated by the popular-token
    heuristic that only triggers on long sequences (autojunk=False)."""
    big = "\n".join(f"x{i} = f(y{i}) + g(z{i}, w{i})" for i in range(120))
    assert len(list(ast.walk(ast.parse(big)))) > _AUTOJUNK_THRESHOLD
    assert code_novelty(big, [big]) == pytest.approx(0.0)


@pytest.mark.unit
def test_novelty_is_name_agnostic():
    # Same structure, different class/method/var names -> AST node TYPES identical.
    renamed = "class B:\n    def n(self):\n        return 2\n"
    assert code_novelty(renamed, [_REF]) == pytest.approx(0.0)


@pytest.mark.unit
def test_structurally_different_source_is_novel():
    different = "import os\n\nfor i in range(10):\n    print(i + os.getpid())\n"
    novelty = code_novelty(different, [_REF])
    assert novelty is not None
    assert novelty > 0.5


@pytest.mark.unit
def test_novelty_is_min_distance_to_any_reference():
    # A candidate identical to the SECOND reference is not novel.
    other = "import os\nx = 1\n"
    assert code_novelty(other, [_REF, other]) == pytest.approx(0.0)


@pytest.mark.unit
def test_unparseable_candidate_returns_none():
    assert code_novelty("def (:", [_REF]) is None


@pytest.mark.unit
def test_no_parseable_reference_returns_none():
    assert code_novelty(_REF, ["def (:"]) is None
