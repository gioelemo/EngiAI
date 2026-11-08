"""The expression language for derived dimensions, and everything it must refuse.

The text comes from a model or a person, so the refusals matter as much as the
arithmetic: an expression is walked node by node and never run as code.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from src.cad import expressions
from src.cad.expressions import ExpressionError, evaluate, names

pytestmark = pytest.mark.unit

_VALUES = {"width": 80.0, "inset": 15.0, "t": 3.0}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("width/2 - inset", 25.0),
        ("-(width/2 - inset)", -25.0),
        ("+t", 3.0),
        ("2 + 3 * 4", 14.0),
        ("(2 + 3) * 4", 20.0),
        ("t**2", 9.0),
        ("2**-1", 0.5),
        ("max(t, 2) * 2", 6.0),
        ("min(width, inset, 100)", 15.0),
        ("abs(t - width)", 77.0),
        ("sqrt(width**2 + 60**2)", 100.0),
        ("round(width / 3)", 27.0),
        ("round(width / 3, 1)", 26.7),
        ("pi * t**2", math.pi * 9),
        (12, 12.0),
        (2.5, 2.5),
    ],
)
def test_arithmetic_over_the_parameters(text, expected):
    assert evaluate(text, _VALUES) == pytest.approx(expected)


def test_names_lists_parameters_but_not_functions_or_constants():
    assert names("min(width, inset) + t * pi") == {"width", "inset", "t"}


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("__import__('os')", "calls __import__()"),
        ("open('x')", "calls open()"),
        ("width.__class__", "attribute"),
        ("[1, 2][0]", "subscript"),
        ("(lambda: 1)()", "calls that()"),
        ("[x for x in (1,)]", "listcomp"),
        ("'text'", "only numbers"),
        ("f'{width}'", "joinedstr"),
        ("True + 1", "only numbers"),
        ("1j", "only numbers"),
        ("(t := 1)", "namedexpr"),
        ("width // 2", "'//'"),
        ("width % 2", "'%'"),
        ("1 if t else 2", "ifexp"),
        ("width > 3", "compare"),
        ("abs(x=1)", "keyword"),
        ("max(*[1, 2])", "unpacks"),
        ("min()", "0 argument"),
        ("sqrt(1, 2)", "2 argument"),
    ],
)
def test_anything_but_arithmetic_is_refused(text, reason):
    with pytest.raises(ExpressionError, match=reason):
        evaluate(text, _VALUES)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("10**10**10", "exponent"),  # refused before anything is computed
        ("width**t", "exponent"),
        ("2**9", "exponent"),
        ("1e309", "finite"),
        ("10**8 * 10**8", "beyond the limit"),
        ("1/0", "divides by zero"),
        ("0**-1", "divides by zero"),
        ("(-8)**0.5", "fractional power"),
        ("sqrt(-1)", "square root of a negative"),
        ("round(1.5, 0.5)", "fractional number of digits"),
        ("1" * 201, "201 characters"),
        ("+".join(["1"] * 40), "too complex"),
        ("-" * 70 + "1", "too complex"),  # parentheses add no nodes; signs do
    ],
)
def test_work_is_bounded(text, reason):
    with pytest.raises(ExpressionError, match=reason):
        evaluate(text, _VALUES)


def test_an_unknown_parameter_gets_a_suggestion():
    with pytest.raises(
        ExpressionError,
        match="unknown parameter 'widht' \\(did you mean 'width'\\?\\)",  # codespell:ignore
    ):
        evaluate("widht / 2", _VALUES)  # codespell:ignore


def test_an_unknown_parameter_without_a_near_match_lists_the_known_ones():
    with pytest.raises(ExpressionError, match="known: inset, t, width"):
        evaluate("zq / 2", _VALUES)


def test_a_bool_is_not_a_dimension():
    with pytest.raises(ExpressionError, match="true or false"):
        evaluate(True, _VALUES)


def test_the_module_never_runs_code():
    """No eval, exec or compile anywhere in the evaluator's own source."""
    tree = ast.parse(Path(expressions.__file__).read_text())
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not called & {"eval", "exec", "compile", "__import__"}
