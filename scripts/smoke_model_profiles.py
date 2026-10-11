#!/usr/bin/env python3
"""Compare local EngiAI model profiles with a side-effect-limited smoke suite.

The suite exercises real model tool calling and real read-only service paths for
web search, RAG, Prusa Connect, and Euler. The design case runs one local
beams2d optimization.

Agents are built normally, so the model *is* offered every schema its agent
binds -- ``HPCAgent`` alone carries ``submit_slurm_job``, ``cancel_slurm_job``
and ``download_job_outputs``. That is deliberate: a profile is only meaningful
if the model chooses from the same tool surface it will see in production. The
safety property is narrower than "not exposed": a call the model returns is
executed only when its name is in :data:`SAFE_TO_EXECUTE`, and anything else
raises instead. So printer-control, SLURM submission, cancellation,
file-transfer and shell-command tools are never *executed* here.

Run inside the chatbot container so its service URLs and broker token match the
production deployment::

    python scripts/smoke_model_profiles.py \
      --models ollama:qwen3.5:4b-mxfp8 ollama:qwen3.5:9b-mxfp8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.agents.engineering_agent import EngineeringAgent  # noqa: E402
from src.agents.hpc_agent import HPCAgent  # noqa: E402
from src.agents.prusa_agent import PrusaAgent  # noqa: E402
from src.agents.rag_agent import RAGAgent  # noqa: E402
from src.agents.search_agent import SearchAgent  # noqa: E402
from src.utils.response_recovery import is_answer_failure  # noqa: E402
from src.utils.response_text import visible_response_text  # noqa: E402

SAFE_TO_EXECUTE = frozenset(
    {
        "get_printers",
        "list_documents",
        "optimize_design",
        "test_hpc_connection",
        "web_search",
    }
)


@dataclass(frozen=True)
class Case:
    """One capability probe and the only tool it may execute."""

    name: str
    agent_type: str
    prompt: str
    expected_tool: str


@dataclass
class Result:
    """Machine-readable outcome for one model and capability."""

    model: str
    case: str
    passed: bool
    tool: str | None
    decision_seconds: float
    roundtrip_seconds: float | None
    detail: str


CASES = (
    Case(
        name="search",
        agent_type="search",
        prompt=(
            "Call web_search now with the query 'ETH Zurich engineering design'. "
            "Do not answer from memory and do not call any other tool."
        ),
        expected_tool="web_search",
    ),
    Case(
        name="rag",
        agent_type="rag",
        prompt=(
            "Call list_documents now to inspect the available research corpus. "
            "Do not call any other tool."
        ),
        expected_tool="list_documents",
    ),
    Case(
        name="design",
        agent_type="engineering",
        prompt=(
            "Call optimize_design directly for a beams2d design with "
            "volume_fraction=0.35, force_distance=0.5, and seed=7. "
            "Do not call any other tool."
        ),
        expected_tool="optimize_design",
    ),
    Case(
        name="prusa",
        agent_type="prusa",
        prompt=(
            "Call get_printers now to read the connected Prusa printers. "
            "Do not start, pause, stop, or modify any print."
        ),
        expected_tool="get_printers",
    ),
    Case(
        name="euler",
        agent_type="hpc",
        prompt=(
            "Call test_hpc_connection with host_alias='euler'. "
            "Do not submit, cancel, transfer, or modify any job or file."
        ),
        expected_tool="test_hpc_connection",
    ),
)


def _build_agent(agent_type: str, model: str):
    if agent_type == "search":
        return SearchAgent(model_name=model, temperature=0)
    if agent_type == "rag":
        return RAGAgent(model_name=model, temperature=0, rag_read_only=True)
    if agent_type == "engineering":
        return EngineeringAgent(model_name=model, temperature=0)
    if agent_type == "prusa":
        return PrusaAgent(model_name=model, temperature=0)
    if agent_type == "hpc":
        return HPCAgent(model_name=model, temperature=0)
    raise ValueError(f"Unknown agent type: {agent_type}")


def _result_has_error(value: Any) -> bool:
    if isinstance(value, dict):
        status = str(value.get("status", "")).lower()
        return status in {"error", "failed"} or "error" in value
    if isinstance(value, list):
        return any(_result_has_error(item) for item in value)
    return False


def _text_or_calls(message: AIMessage, valid_tools: set[str]) -> bool:
    if is_answer_failure(message) or message.invalid_tool_calls:
        return False
    calls = message.tool_calls or []
    if calls:
        return all(str(call.get("name")) in valid_tools for call in calls)
    return bool(visible_response_text(message.content))


def _run_case(model: str, case: Case) -> Result:
    agent = _build_agent(case.agent_type, model)
    messages: list[AnyMessage] = [
        SystemMessage(content=agent._get_system_prompt()),
        HumanMessage(content=case.prompt),
    ]

    started = time.perf_counter()
    try:
        reply = agent._invoke_llm_with_tools(messages)
    except Exception as exc:
        return Result(
            model=model,
            case=case.name,
            passed=False,
            tool=None,
            decision_seconds=time.perf_counter() - started,
            roundtrip_seconds=None,
            detail=f"model call failed: {type(exc).__name__}: {exc}",
        )
    decision_seconds = time.perf_counter() - started

    calls = reply.tool_calls or []
    tool_name = str(calls[0].get("name")) if calls else None
    if len(calls) != 1 or tool_name != case.expected_tool:
        return Result(
            model=model,
            case=case.name,
            passed=False,
            tool=tool_name,
            decision_seconds=decision_seconds,
            roundtrip_seconds=None,
            detail=f"expected one {case.expected_tool} call; received {calls!r}",
        )
    if tool_name not in SAFE_TO_EXECUTE:
        raise RuntimeError(f"Refusing to execute non-allow-listed tool: {tool_name}")

    tool = agent.tools_by_name[tool_name]
    try:
        tool_result = tool.invoke(calls[0].get("args") or {})
    except Exception as exc:
        return Result(
            model=model,
            case=case.name,
            passed=False,
            tool=tool_name,
            decision_seconds=decision_seconds,
            roundtrip_seconds=None,
            detail=f"safe tool failed: {type(exc).__name__}: {exc}",
        )
    if _result_has_error(tool_result):
        return Result(
            model=model,
            case=case.name,
            passed=False,
            tool=tool_name,
            decision_seconds=decision_seconds,
            roundtrip_seconds=None,
            detail=f"safe tool returned an error: {str(tool_result)[:300]}",
        )

    tool_message = ToolMessage(
        content=str(tool_result)[:6000],
        tool_call_id=str(calls[0]["id"]),
    )
    roundtrip_started = time.perf_counter()
    try:
        followup = agent._invoke_llm_with_tools([*messages, reply, tool_message])
    except Exception as exc:
        return Result(
            model=model,
            case=case.name,
            passed=False,
            tool=tool_name,
            decision_seconds=decision_seconds,
            roundtrip_seconds=time.perf_counter() - roundtrip_started,
            detail=f"tool-result round trip failed: {type(exc).__name__}: {exc}",
        )
    roundtrip_seconds = time.perf_counter() - roundtrip_started
    valid_tools = set(agent.tools_by_name)
    passed = _text_or_calls(followup, valid_tools)
    return Result(
        model=model,
        case=case.name,
        passed=passed,
        tool=tool_name,
        decision_seconds=decision_seconds,
        roundtrip_seconds=roundtrip_seconds,
        detail="safe tool and result round trip succeeded"
        if passed
        else "empty follow-up",
    )


def _run_error_recovery(model: str) -> Result:
    agent = SearchAgent(model_name=model, temperature=0)
    call_id = "synthetic-search-failure"
    messages: list[AnyMessage] = [
        SystemMessage(content=agent._get_system_prompt()),
        HumanMessage(content="Search the web for ETH Zurich engineering design."),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "web_search",
                    "args": {"query": "ETH Zurich engineering design"},
                    "id": call_id,
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content='{"error":"temporary upstream failure; retry or explain"}',
            tool_call_id=call_id,
        ),
        HumanMessage(
            content=(
                "Recover from that error. Retry with web_search or explain the "
                "temporary failure; do not invent another tool name."
            )
        ),
    ]

    started = time.perf_counter()
    try:
        reply = agent._invoke_llm_with_tools(messages)
    except Exception as exc:
        return Result(
            model=model,
            case="error_recovery",
            passed=False,
            tool=None,
            decision_seconds=time.perf_counter() - started,
            roundtrip_seconds=None,
            detail=f"recovery call failed: {type(exc).__name__}: {exc}",
        )

    calls = reply.tool_calls or []
    valid = _text_or_calls(reply, {"web_search"})
    return Result(
        model=model,
        case="error_recovery",
        passed=valid,
        tool=str(calls[0].get("name")) if calls else None,
        decision_seconds=time.perf_counter() - started,
        roundtrip_seconds=None,
        detail="recovered without inventing a tool" if valid else repr(reply.content),
    )


def _print_result(result: Result) -> None:
    status = "PASS" if result.passed else "FAIL"
    latency = f"{result.decision_seconds:.1f}s"
    if result.roundtrip_seconds is not None:
        latency += f" + {result.roundtrip_seconds:.1f}s"
    print(
        f"  {status:4} {result.case:15} {latency:>15} "
        f"tool={result.tool or '-'} | {result.detail}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    results: list[Result] = []
    for model in args.models:
        print(f"\nMODEL {model}")
        for case in CASES:
            result = _run_case(model, case)
            results.append(result)
            _print_result(result)
        recovery = _run_error_recovery(model)
        results.append(recovery)
        _print_result(recovery)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps([asdict(result) for result in results], indent=2) + "\n"
        )

    print("\nSUMMARY")
    for model in args.models:
        model_results = [result for result in results if result.model == model]
        passed = sum(result.passed for result in model_results)
        print(f"  {model}: {passed}/{len(model_results)} passed")
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
