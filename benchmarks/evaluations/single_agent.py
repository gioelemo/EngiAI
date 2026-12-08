"""A single-agent baseline: one agent with every specialist's tools, no supervisor.

The supervisor routes each request to a specialist (engineering, HPC, search,
retrieval, ...) and passes it a scoped instruction. This baseline removes that
layer: one agent receives the union of the tools the specialists have in the run,
and a system prompt made of each specialist's own prompt, unchanged, under a short
header. Model, temperature, seed, prompts and step limit are the harness's, so the
comparison with the supervisor isolates routing and the smaller tool set of each
specialist.

The specialists are taken from a ``SupervisorAgent`` built for the same run, with
the gates its delegation nodes apply, so the union is exactly what the supervisor
could have used:

- an agent without tools is left out (the retrieval agent without MMORE, the
  printer agent without its MCP server), as the supervisor answers for those itself;
- web search and arXiv are left out when ``SKIP_SEARCH`` / ``SKIP_ARXIV`` disable
  their nodes, as the retrieval benchmark does;
- the CLI agent is left out. The supervisor interrupts for a person's confirmation
  before it runs a command, so in an unattended benchmark run no command ever ran.

Two per-specialist loop guards do not carry over: the retrieval agent's cap of six
tool calls and the HPC agent's submission budget. The harness's step limit bounds
the single agent instead. Neither binds on the workflow benchmark, whose trials
make at most seven tool calls.

Run it through the evaluation harness with ``--agent-config single``.
"""

from __future__ import annotations

import os
from typing import Any

from src.agents.base_agent import BaseAgent
from src.agents.supervisor_agent import SupervisorAgent
from src.utils.prompts import _is_eval_mode, strip_suggested_prompts

SINGLE_AGENT_PROBLEMS = ("beams2d", "photonics2d", "rag_beams2d")

SINGLE_AGENT_HEADER = """\
# Role
You are EngiAI, an assistant for engineering design. You have the tools of all of
EngiAI's specialists. Each section below gives the instructions one specialist
receives for its tools. Use the tools the request needs, in the order it needs
them, and answer the user when the request is done."""


def _skipped(name: str) -> bool:
    return os.getenv(name, "false").lower() == "true"


def available_specialists(supervisor: SupervisorAgent) -> list[tuple[str, BaseAgent]]:
    """The specialists the supervisor could delegate to in this run, with a title."""
    candidates: list[tuple[str, BaseAgent | None]] = [
        ("Engineering design", supervisor.engineering_agent),
        ("HPC cluster", supervisor.hpc_agent),
        ("Web search", None if _skipped("SKIP_SEARCH") else supervisor.search_agent),
        ("Document retrieval", supervisor.rag_agent),
        ("arXiv papers", None if _skipped("SKIP_ARXIV") else supervisor.arxiv_agent),
        ("3D printing", supervisor.prusa_agent),
        ("Whiteboard", supervisor._canvas_available()),
        ("Parametric CAD", supervisor._cad_available()),
    ]
    return [(title, agent) for title, agent in candidates if agent and agent.tools]


def union_tools(specialists: list[tuple[str, BaseAgent]]) -> list[Any]:
    """Every specialist's tools, once each, in the specialists' order."""
    tools: dict[str, Any] = {}
    for _, agent in specialists:
        for tool in agent.tools:
            tools.setdefault(tool.name, tool)
    return list(tools.values())


class SingleAgent(BaseAgent):
    """One agent with the union of the specialists' tools and prompts."""

    def __init__(
        self,
        model_name: str | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        rag_read_only: bool = False,
    ) -> None:
        supervisor = SupervisorAgent(
            model_name=model_name,
            temperature=temperature,
            seed=seed,
            rag_read_only=rag_read_only,
        )
        self.specialists = available_specialists(supervisor)
        super().__init__(
            model_name=supervisor.model_name,
            temperature=supervisor.temperature,
            seed=supervisor.seed,
        )

    @property
    def graph(self) -> Any:
        """The compiled graph, under the name the harness's salvage reads."""
        return self.agent

    def _create_tools(self) -> list:
        return union_tools(self.specialists)

    def _get_system_prompt(self) -> str:
        """The header, then each specialist's prompt as it would receive it.

        Each section is stripped on its own: the suggested-prompts pattern runs to
        the end of the text, so stripping the joined prompt would cut every
        section after the first.
        """
        sections = [SINGLE_AGENT_HEADER]
        for title, agent in self.specialists:
            prompt = agent._get_system_prompt()
            if _is_eval_mode():
                prompt = strip_suggested_prompts(prompt)
            sections.append(f"# {title}\n\n{prompt.strip()}")
        return "\n\n".join(sections)
