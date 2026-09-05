#!/usr/bin/env python3
"""Live tool-calling smoke test, for use after a langchain-ecosystem bump.

Every test in the repo mocks the LLM with ``GenericFakeChatModel``, so nothing
in CI exercises ``langchain-openai`` / ``langchain-google-genai`` against the
real API. A minor bump can change tool-argument coercion without failing a
single mocked test. This hits the API once per model and checks the contract
the benchmark scorers depend on:

1. the model emits a tool call at all (the ``bind_tools`` schema survived)
2. the call is named correctly and carries every requested argument
3. argument VALUES round-trip numerically -- the STL scorer compares floats
   with a +/-0.05 tolerance, so a str-typed ``"0.58"`` would silently fail
4. argument TYPES are native (``float``/``bool``, not ``str``)
5. an AIMessage + ToolMessage history is accepted on a follow-up turn, which
   is what every agent graph does after ``tool_node``

Costs two API calls per model. Not collected by pytest (``testpaths =
["tests"]``); run it by hand before trusting a bump in a benchmark grid.

Run:  python scripts/smoke_tool_calling.py [--models openai:gpt-4.1 ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_ROOT / ".env")

from langchain.chat_models import init_chat_model  # noqa: E402
from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402

from src.tools.stl_export import convert_design_to_stl  # noqa: E402

# Mirrors a workflow-random prompt: explicit values the scorer later validates.
PROMPT = (
    "Convert the design at outputs/beams2d_design.npy to STL with these exact "
    "parameters: apply a 0.58 density threshold, scale the X and Y dimensions "
    "by 2.47, extrude by 17.9 units in Z, and mirror the design across the "
    "y-axis. Call the tool, do not ask for confirmation."
)

# (arg name, expected value, tolerance); tolerance None means an exact bool.
EXPECTED: list[tuple[str, Any, float | None]] = [
    ("threshold", 0.58, 0.05),
    ("scale_xy", 2.47, 0.05),
    ("scale_z", 17.9, 0.05),
    ("mirror_y", True, None),
]


def _report(ok: bool, msg: str) -> bool:
    print(f"  {'PASS' if ok else 'FAIL'}  {msg}")
    return ok


def _check_bool(key: str, got: Any, want: Any) -> bool:
    if not isinstance(got, bool):
        return _report(
            False, f"{key}: expected native bool, got {type(got).__name__} {got!r}"
        )
    if got is not want:
        return _report(False, f"{key}: expected {want}, got {got}")
    return _report(True, f"{key} = {got} (bool)")


def _check_number(key: str, got: Any, want: float, tol: float) -> bool:
    # bool is a subclass of int, so exclude it explicitly.
    if isinstance(got, bool) or not isinstance(got, (int, float)):
        return _report(
            False, f"{key}: expected native number, got {type(got).__name__} {got!r}"
        )
    if abs(float(got) - want) > tol:
        return _report(False, f"{key}: {got} not within +/-{tol} of {want}")
    return _report(True, f"{key} = {got} (within +/-{tol} of {want})")


def _check_args(args: dict[str, Any]) -> bool:
    ok = True
    for key, want, tol in EXPECTED:
        if key not in args:
            ok = _report(False, f"missing arg {key!r}") and ok
        elif tol is None:
            ok = _check_bool(key, args[key], want) and ok
        else:
            ok = _check_number(key, args[key], want, tol) and ok
    return ok


def _check_roundtrip(bound: Any, messages: list, reply: Any, calls: list) -> bool:
    """Replay what an agent graph does after tool_node: AIMessage then results."""
    results = [
        ToolMessage(
            content='{"status": "success", "stl_file": "outputs/x.stl"}',
            tool_call_id=call["id"],
        )
        for call in calls
    ]
    try:
        follow = bound.invoke([*messages, reply, *results])
    except Exception as e:
        return _report(False, f"tool-result round-trip raised: {type(e).__name__}: {e}")

    text = follow.content if isinstance(follow.content, str) else str(follow.content)
    if not text.strip():
        return _report(False, "round-trip returned empty content")
    return _report(True, f"round-trip accepted, replied: {text.strip()[:90]!r}")


def check(model: str) -> bool:
    print(f"\n{'=' * 68}\nMODEL: {model}\n{'=' * 68}")
    try:
        llm = init_chat_model(model, temperature=0)
    except Exception as e:
        return _report(False, f"init_chat_model raised: {type(e).__name__}: {e}")

    bound = llm.bind_tools([convert_design_to_stl])
    messages = [HumanMessage(content=PROMPT)]

    try:
        reply = bound.invoke(messages)
    except Exception as e:
        return _report(False, f"invoke raised: {type(e).__name__}: {e}")

    calls = getattr(reply, "tool_calls", None) or []
    if not calls:
        return _report(
            False, f"no tool_calls emitted. content={str(reply.content)[:120]!r}"
        )

    ok = _report(True, f"emitted {len(calls)} tool call(s)")
    call = calls[0]
    ok = (
        _report(
            call.get("name") == "convert_design_to_stl",
            f"tool name: {call.get('name')}",
        )
        and ok
    )

    args = call.get("args") or {}
    print(f"  args: {args}")
    ok = _check_args(args) and ok
    return _check_roundtrip(bound, messages, reply, calls) and ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["openai:gpt-4.1", "google_genai:gemini-3-flash-preview"],
        help="Model specs in init_chat_model form (provider:model).",
    )
    args = parser.parse_args()

    results = {model: check(model) for model in args.models}

    print(f"\n{'=' * 68}\nSUMMARY\n{'=' * 68}")
    for model, passed in results.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {model}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
