"""Arithmetic over a part's parameters, without ever running code.

A dimension may be derived from others, ``"width/2 - inset"``. The text comes
from a model or a person, so it is parsed with ``ast`` and walked here node by
node: only numbers, parameter names, ``pi``, ``+ - * / **``, unary signs and
``min max abs sqrt round`` are understood, and nothing is ever passed to
``eval``, ``exec`` or ``compile``. The limits below bound the work any one
expression can cause.
"""

from __future__ import annotations

import ast
import difflib
import math
from collections.abc import Callable, Mapping

MAX_LENGTH = 200
MAX_NODES = 64
# An exponent must be a literal no larger than this, checked before computing,
# so 10**10**10 is refused rather than attempted.
MAX_EXPONENT = 8
# Any intermediate result beyond this is refused; a part is at most 2 m.
MAX_MAGNITUDE = 1e12

CONSTANTS = {"pi": math.pi}
FUNCTIONS: dict[str, tuple[Callable[..., float], int, int]] = {
    # name: (function, fewest arguments, most arguments)
    "min": (min, 1, 16),
    "max": (max, 1, 16),
    "abs": (abs, 1, 1),
    "sqrt": (math.sqrt, 1, 1),
    "round": (round, 1, 2),
}
# Names a parameter may not take.
RESERVED = frozenset({*CONSTANTS, *FUNCTIONS, "part"})

_OPERATORS: dict[type, Callable[[float, float], float]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
}


class ExpressionError(ValueError):
    """An expression that cannot be accepted or evaluated, and why."""


def parse(text: str) -> ast.Expression:
    """The checked syntax tree of ``text``; raises ExpressionError if it is not allowed."""
    if not isinstance(text, str):
        msg = f"an expression must be text, got {type(text).__name__}"
        raise ExpressionError(msg)
    if len(text) > MAX_LENGTH:
        msg = f"is {len(text)} characters long; the limit is {MAX_LENGTH}"
        raise ExpressionError(msg)
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as e:
        msg = f"is not a valid expression ({e.msg})"
        raise ExpressionError(msg) from None
    except (RecursionError, MemoryError):
        msg = "is nested too deeply"
        raise ExpressionError(msg) from None
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_NODES:
        msg = f"is too complex ({len(nodes)} parts; the limit is {MAX_NODES})"
        raise ExpressionError(msg)
    for node in nodes:
        _check_node(node)
    return tree


def _check_node(node: ast.AST) -> None:  # noqa: PLR0911, PLR0912 -- one case per node type
    if isinstance(node, (ast.Expression, ast.Load, ast.UAdd, ast.USub)):
        return
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _OPERATORS:
            msg = f"uses '{_operator_text(node.op)}', which is not allowed (only + - * / **)"
            raise ExpressionError(msg)
        if isinstance(node.op, ast.Pow):
            _check_exponent(node.right)
        return
    if type(node) in _OPERATORS:  # the operator nodes themselves
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            msg = "uses an operator that is not allowed (only + - * / **)"
            raise ExpressionError(msg)
        return
    if isinstance(node, ast.Constant):
        # bool is an int subclass, and True + 1 is not a dimension.
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            msg = f"contains {node.value!r}; only numbers are allowed"
            raise ExpressionError(msg)
        return
    if isinstance(node, ast.Name):
        return
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            name = node.func.id if isinstance(node.func, ast.Name) else "that"
            msg = f"calls {name}(), which is not allowed (only {', '.join(FUNCTIONS)})"
            raise ExpressionError(msg)
        if node.keywords:
            msg = f"passes a keyword argument to {node.func.id}()"
            raise ExpressionError(msg)
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            msg = f"unpacks arguments into {node.func.id}()"
            raise ExpressionError(msg)
        _, fewest, most = FUNCTIONS[node.func.id]
        if not fewest <= len(node.args) <= most:
            msg = f"gives {node.func.id}() {len(node.args)} argument(s)"
            raise ExpressionError(msg)
        return
    msg = f"contains {type(node).__name__.lower()} syntax, which is not allowed"
    raise ExpressionError(msg)


def _check_exponent(node: ast.AST) -> None:
    value = node
    if isinstance(value, ast.UnaryOp) and isinstance(value.op, (ast.UAdd, ast.USub)):
        value = value.operand
    if not (
        isinstance(value, ast.Constant)
        and isinstance(value.value, (int, float))
        and not isinstance(value.value, bool)
        and abs(value.value) <= MAX_EXPONENT
    ):
        msg = f"has an exponent that is not a number between -{MAX_EXPONENT} and {MAX_EXPONENT}"
        raise ExpressionError(msg)


def _operator_text(op: ast.AST) -> str:
    symbols: dict[type, str] = {
        ast.FloorDiv: "//",
        ast.Mod: "%",
        ast.MatMult: "@",
        ast.BitAnd: "&",
        ast.BitOr: "|",
        ast.BitXor: "^",
        ast.LShift: "<<",
        ast.RShift: ">>",
    }
    return symbols.get(type(op), type(op).__name__)


def names(text: str) -> set[str]:
    """The parameter names ``text`` refers to (constants and functions excluded)."""
    tree = parse(text)
    called = {
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    return {
        n.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and n.id not in CONSTANTS and n.id not in called
    }


def evaluate(expression: float | int | str, values: Mapping[str, float]) -> float:
    """The value of a number or an expression, given the parameters' values."""
    if isinstance(expression, bool):
        msg = "a dimension cannot be true or false"
        raise ExpressionError(msg)
    if isinstance(expression, (int, float)):
        return _bounded(float(expression))
    tree = parse(expression)
    return _bounded(_eval(tree.body, values))


def _eval(node: ast.AST, values: Mapping[str, float]) -> float:  # noqa: PLR0911, PLR0912 -- one case per node type
    if isinstance(node, ast.Constant):
        assert isinstance(node.value, (int, float))  # parse() admits nothing else
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in CONSTANTS:
            return CONSTANTS[node.id]
        if node.id in values:
            return float(values[node.id])
        known = sorted(values)
        close = difflib.get_close_matches(node.id, known, n=1)
        hint = (
            f" (did you mean '{close[0]}'?)"
            if close
            else (f" (known: {', '.join(known)})" if known else "")
        )
        msg = f"uses unknown parameter '{node.id}'{hint}"
        raise ExpressionError(msg)
    if isinstance(node, ast.UnaryOp):
        operand = _eval(node.operand, values)
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left, values), _eval(node.right, values)
        if isinstance(node.op, ast.Div) and right == 0:
            msg = "divides by zero"
            raise ExpressionError(msg)
        if isinstance(node.op, ast.Pow) and left < 0 and not float(right).is_integer():
            msg = "raises a negative number to a fractional power"
            raise ExpressionError(msg)
        if isinstance(node.op, ast.Pow) and left == 0 and right < 0:
            msg = "divides by zero"
            raise ExpressionError(msg)
        return _bounded(_OPERATORS[type(node.op)](left, right))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        args = [_eval(arg, values) for arg in node.args]
        if node.func.id == "sqrt" and args[0] < 0:
            msg = "takes the square root of a negative number"
            raise ExpressionError(msg)
        if node.func.id == "round" and len(args) == 2:  # noqa: PLR2004
            if not args[1].is_integer():
                msg = "rounds to a fractional number of digits"
                raise ExpressionError(msg)
            return _bounded(float(round(args[0], int(args[1]))))
        function = FUNCTIONS[node.func.id][0]
        return _bounded(float(function(*args)))
    msg = "contains syntax that is not allowed"  # unreachable after parse()
    raise ExpressionError(msg)


def _bounded(value: float) -> float:
    if not math.isfinite(value):
        msg = "does not give a finite number"
        raise ExpressionError(msg)
    if abs(value) > MAX_MAGNITUDE:
        msg = f"gives {value:.3g}, beyond the limit of {MAX_MAGNITUDE:.0e}"
        raise ExpressionError(msg)
    return value
