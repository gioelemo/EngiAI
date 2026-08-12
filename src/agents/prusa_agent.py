"""
Prusa 3D Printer agent with MCP server integration.

This agent specializes in interacting with Prusa Connect to manage
3D printers, monitor print jobs, and control printer operations.
"""

import logging
import os
from typing import Any, Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from config import config
from src.checkpoint import get_checkpointer
from src.models.state import MessagesState
from src.tools.mcp_client import MCPSSEClient
from src.tools.mcp_tools import call_mcp_tool_sync, load_mcp_tools
from src.utils.prompts import (
    PRUSA_AGENT_SYSTEM_PROMPT,
    _is_eval_mode,
    strip_suggested_prompts,
)

logger = logging.getLogger(__name__)


class PrusaAgent:
    """Agent specialized in 3D printer management via Prusa Connect."""

    def __init__(
        self,
        model_name: str | None = None,
        skip_mcp: bool = False,
        temperature: float | None = None,
        seed: int | None = None,
    ):
        """Initialize the Prusa agent.

        Args:
            model_name: Name of the LLM model to use (defaults to config.llm_model)
            skip_mcp: Skip MCP server initialization (useful for testing)
            temperature: Model temperature (defaults to config.llm_temperature)
            seed: Random seed for model (defaults to config.llm_seed)
        """
        self.model_name = model_name or config.llm_model
        self.temperature = (
            temperature if temperature is not None else config.llm_temperature
        )
        self.seed = seed if seed is not None else config.llm_seed

        # Build model kwargs
        model_kwargs: dict[str, Any] = {"temperature": self.temperature}
        if self.seed is not None:
            model_kwargs["seed"] = self.seed

        self.llm = init_chat_model(self.model_name, **model_kwargs)

        # Check if MCP should be skipped (for testing or when not available)
        skip_mcp = skip_mcp or os.getenv("SKIP_MCP", "false").lower() == "true"

        if skip_mcp:
            # Initialize with empty tools for testing
            self.tools = []
            self.tools_by_name = {}
            self.llm_with_tools = self.llm
            self.mcp_client = None
        else:
            # Set up HTTP connection to external Prusa MCP server
            mcp_server_url = os.getenv("PRUSA_MCP_URL", "http://localhost:8765")
            self.mcp_client = MCPSSEClient(server_url=mcp_server_url)

            # Initialize tools synchronously.
            #
            # A server that is not there must not take the app down. The
            # supervisor builds every agent in its own __init__, so an
            # exception here surfaces as "the assistant failed to start" --
            # with a printer stack trace, whatever the user was actually trying
            # to do. That became reachable in ordinary use once SKIP_MCP turned
            # into a master switch over the whiteboard as well: enabling the
            # canvas enables this agent too, so running the canvas server
            # without the printer server crashed startup.
            try:
                self.tools = load_mcp_tools(self.mcp_client)
            except Exception:
                logger.warning(
                    "Prusa MCP server unreachable at %s; the printer agent will "
                    "have no tools",
                    mcp_server_url,
                    exc_info=True,
                )
                self.tools = []
            self.tools_by_name = {tool.name: tool for tool in self.tools}
            self.llm_with_tools = self.llm.bind_tools(self.tools)  # type: ignore[assignment]

        # Build the agent graph
        self.agent = self._build_agent()

    def _call_mcp_tool_sync(self, tool_name: str, **kwargs):
        """Call an MCP tool synchronously using the HTTP client."""
        return call_mcp_tool_sync(self.mcp_client, tool_name, **kwargs)

    def _llm_call(self, state: MessagesState) -> dict:
        """LLM decides whether to call a tool or not.

        Args:
            state: Current conversation state

        Returns:
            Updated state with LLM response
        """
        prompt = PRUSA_AGENT_SYSTEM_PROMPT
        if _is_eval_mode():
            prompt = strip_suggested_prompts(prompt)
        messages: list[AnyMessage] = [SystemMessage(content=prompt)] + state["messages"]

        # Count LLM calls, but reset on new user messages
        # Check if the last message is from user (new turn)
        current_calls = state.get("llm_calls", 0)
        if state["messages"] and hasattr(state["messages"][-1], "type"):
            last_msg_type = getattr(state["messages"][-1], "type", None)
            # Reset counter on new human message
            if last_msg_type == "human":
                current_calls = 0

        response = self.llm_with_tools.invoke(messages)

        # Companion to the guard in _should_continue, and again mirroring
        # BaseAgent: strip hallucinated tool calls so they never enter the
        # message history at all. Left in, they are counted by benchmark
        # scorers and, on OpenAI, a tool_call_id with no matching response is
        # rejected outright on the next request.
        if not self.tools and isinstance(response, AIMessage) and response.tool_calls:
            logger.warning(
                "PrusaAgent: stripping hallucinated tool call(s) %s -- no tools "
                "are bound",
                [call.get("name") for call in response.tool_calls],
            )
            response.tool_calls = []
            response.additional_kwargs.pop("function_call", None)
            response.additional_kwargs.pop("tool_calls", None)

        return {
            "messages": [response],
            "llm_calls": current_calls + 1,
        }

    def _tool_node(self, state: MessagesState) -> dict:
        """Execute tool calls from the LLM.

        Args:
            state: Current conversation state

        Returns:
            Updated state with tool results
        """
        last_message = state["messages"][-1]

        # Type guard: only AIMessage has tool_calls
        if not isinstance(last_message, AIMessage):
            return {"messages": []}

        tool_calls = last_message.tool_calls

        # Execute each tool call
        outputs: list[ToolMessage] = []
        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            # Get the tool and invoke it
            tool = self.tools_by_name.get(tool_name)
            if not tool:
                outputs.append(
                    ToolMessage(
                        content=f"Error: Tool '{tool_name}' not found",
                        name=tool_name,
                        tool_call_id=tool_call["id"],
                    )
                )
                continue

            try:
                logger = logging.getLogger(__name__)
                logger.debug(f"Invoking tool '{tool_name}' with args: {tool_args}")
                result = tool.invoke(tool_args)
                logger.debug(
                    f"Tool '{tool_name}' result: {result[:200] if result else '(empty)'}"
                )
                outputs.append(
                    ToolMessage(
                        content=str(result),
                        name=tool_name,
                        tool_call_id=tool_call["id"],
                    )
                )
            except Exception as e:
                logger = logging.getLogger(__name__)
                logger.exception(f"Error invoking tool '{tool_name}'")
                outputs.append(
                    ToolMessage(
                        content=f"Error executing {tool_name}: {e!s}",
                        name=tool_name,
                        tool_call_id=tool_call["id"],
                    )
                )

        return {"messages": outputs}

    def _should_continue(
        self, state: MessagesState
    ) -> Literal["tools", "summarize", "end"]:
        """Decide whether to continue the conversation.

        Args:
            state: Current conversation state

        Returns:
            Next node to execute: 'tools', 'summarize', or 'end'
        """
        last_message = state["messages"][-1]

        # If LLM made a tool call, execute it
        # Only AIMessage has tool_calls attribute
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            # Guard mirroring BaseAgent: some models (Gemini especially) emit
            # tool calls even against bind_tools([]). Routing to the tool node
            # would answer each one with "Tool not found" and loop back until
            # max_calls, spending twenty-odd LLM calls to say the printer is
            # unavailable. This agent reimplements BaseAgent's graph, so it does
            # not inherit that guard -- and a server that is merely unreachable
            # now reaches this state during work that has nothing to do with
            # printers.
            if not self.tools:
                logger.warning(
                    "PrusaAgent: LLM emitted tool calls but the agent has no "
                    "tools -- ignoring"
                )
                return "end"
            return "tools"

        # Check if we've hit the maximum number of LLM calls in this turn
        # This prevents infinite loops while allowing reasonable tool use
        max_calls = 20  # Increased limit to allow more tool interactions
        if state.get("llm_calls", 0) >= max_calls:
            return "summarize"

        # Otherwise, we're done with this turn
        return "end"

    def _summarize_node(self, state: MessagesState) -> dict:
        """Summarize the conversation when hitting max iterations.

        Args:
            state: Current conversation state

        Returns:
            Updated state with summary message
        """
        summary_prompt = """The conversation has reached the maximum number of iterations.
Please provide a brief summary of what was accomplished and any next steps."""

        messages: list[AnyMessage] = state["messages"] + [
            SystemMessage(content=summary_prompt)
        ]

        response = self.llm.invoke(messages)

        return {"messages": [AIMessage(content=response.content)]}

    def _build_agent(self):
        """Build the agent workflow graph.

        Returns:
            Compiled agent graph
        """
        # Build the graph
        workflow = StateGraph(MessagesState)

        # Add nodes
        workflow.add_node("agent", self._llm_call)
        workflow.add_node("tools", self._tool_node)
        workflow.add_node("summarize", self._summarize_node)

        # Set entry point
        workflow.add_edge(START, "agent")

        # Add conditional edges
        workflow.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "tools": "tools",
                "summarize": "summarize",
                "end": END,
            },
        )

        # After tool execution, go back to agent
        workflow.add_edge("tools", "agent")
        workflow.add_edge("summarize", END)

        # Compile with persistent checkpointer
        checkpointer = get_checkpointer()
        return workflow.compile(checkpointer=checkpointer)

    def invoke(self, state, config):
        """Invoke the Prusa agent.

        Args:
            state: Current conversation state
            config: Configuration including thread_id

        Returns:
            Updated state with agent responses
        """
        return self.agent.invoke(state, config)
