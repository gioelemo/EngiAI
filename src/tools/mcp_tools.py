"""Shared plumbing for exposing an MCP server's tools as LangChain tools.

Extracted from ``PrusaAgent`` so a second MCP-backed agent does not have to
duplicate it. The event-loop handling and tool wrapping moved unchanged; the
JSON-schema type mapping was folded from an if/elif chain into
:data:`_TYPE_MAP`. Two entry points:

- :func:`call_mcp_tool_sync` -- invoke one tool on a connected client.
- :func:`load_mcp_tools` -- list a server's tools and wrap each as a
  ``StructuredTool`` whose ``args_schema`` is generated from the MCP JSON
  schema.

Schema limitation (deliberate, do not "fix" casually)
-----------------------------------------------------
:func:`_build_args_schema` maps only ``integer`` / ``number`` / ``boolean`` and
defaults **everything else to ``str``** -- arrays and nested objects collapse to
a string field. Widening it would change the schema of every existing Prusa
tool, and therefore every benchmark number already reported against them. Any
MCP server written for this loader should keep its tool arguments scalar and
pass structured payloads as JSON *strings* (which is also what
``excalidraw-mcp``'s own ``create_view(elements: string)`` does). A collapse is
logged at debug level so it is visible when it happens.
"""

import asyncio
import concurrent.futures
import contextlib
import logging
from collections.abc import Callable
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, create_model

logger = logging.getLogger(__name__)

# Try to import nest_asyncio for better async compatibility.
#
# Bound to None rather than left undefined on ImportError: the call site is
# guarded by NEST_ASYNCIO_AVAILABLE, but static analysis cannot correlate the
# two and reports the name as possibly unbound. Annotating it Any also keeps the
# guarded attribute access clean. Tests patch NEST_ASYNCIO_AVAILABLE, so that
# flag stays the thing the branch keys on.
nest_asyncio: Any
try:
    import nest_asyncio  # type: ignore[import-untyped,no-redef]

    NEST_ASYNCIO_AVAILABLE = True
except ImportError:
    nest_asyncio = None
    NEST_ASYNCIO_AVAILABLE = False

_LOG_PREVIEW_CHARS = 200

# JSON schema primitive -> Python type. Anything absent collapses to ``str``.
_TYPE_MAP: dict[str, type] = {
    "integer": int,
    "number": float,
    "boolean": bool,
    "string": str,
}

HiddenArgs = Callable[[], dict[str, Any]]
# Returns text to hand back to the model instead of running the tool, or
# None to let the call through. See src/tools/print_confirmation.guard.
ToolGate = Callable[[str, dict[str, Any]], "str | None"]


def _preview(value: Any) -> str:
    """Render ``value`` for a log line, capped at ``_LOG_PREVIEW_CHARS``."""
    text = str(value)
    if len(text) <= _LOG_PREVIEW_CHARS:
        return text
    return f"{text[:_LOG_PREVIEW_CHARS]}... ({len(text)} chars)"


def call_mcp_tool_sync(client: Any, tool_name: str, **kwargs: Any) -> str:
    """Call an MCP tool synchronously through ``client``.

    Args:
        client: An MCP client exposing ``call_tool_sync``.
        tool_name: Name of the tool to invoke.
        **kwargs: Arguments forwarded to the tool.

    Returns:
        The tool's textual result, or an error string if the client is unset.
    """
    if not client:
        return "MCP client not initialized"

    # Truncated like the result below: the canvas tools pass a whole serialized
    # scene as a single argument, so logging kwargs in full would put the entire
    # drawing into the log on every call.
    logger.info(f"Calling MCP tool '{tool_name}' with kwargs: {_preview(kwargs)}")
    result = client.call_tool_sync(tool_name, **kwargs)
    logger.info(
        f"MCP tool '{tool_name}' returned: "
        f"{result[:_LOG_PREVIEW_CHARS] if result else '(empty)'}"
    )
    return result


def _list_tools_sync(client: Any) -> list[Any]:
    """List the server's tools, keeping the connection alive for later calls.

    The four branches cover every event-loop situation this runs in: agent
    construction on a bare thread, construction inside a running loop (Streamlit
    with nest_asyncio available, or without it), and a loop that exists but is
    idle.
    """

    async def _load():
        """Load tools but DON'T disconnect - keep connection alive for tool calls."""
        try:
            tools = await client.list_tools()
        except Exception:
            # Ensure we disconnect even if there's an error
            with contextlib.suppress(Exception):
                await client.disconnect()
            raise
        else:
            # DON'T disconnect here - we need the connection for subsequent tool
            # calls. The connection will be reused for actual tool invocations.
            return tools

    # Get tool list - try to use existing event loop or create new one
    loop: asyncio.AbstractEventLoop | None
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            loop = None
    except RuntimeError:
        loop = None

    if loop is None:
        # No event loop in current thread, create a new one
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(_load())
    if loop.is_running():
        # We're in an async context, need to handle this differently
        if NEST_ASYNCIO_AVAILABLE:
            nest_asyncio.apply(loop)
            return loop.run_until_complete(_load())
        # Fallback: run in new thread
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(lambda: asyncio.run(_load()))
            return future.result()
    # Loop exists but not running
    return loop.run_until_complete(_load())


def _build_args_schema(
    tool_name: str,
    input_schema: dict | None,
    hidden: frozenset[str],
) -> type[BaseModel] | None:
    """Build a pydantic args model from an MCP tool's JSON schema.

    Properties named in ``hidden`` are omitted so the LLM never sees them;
    :func:`load_mcp_tools` merges their values back in at call time.

    Returns ``None`` when the schema carries no usable properties, which makes
    ``StructuredTool`` fall back to inferring from the wrapper signature.
    """
    if not input_schema or "properties" not in input_schema:
        return None

    properties = input_schema["properties"]
    required = input_schema.get("required", [])
    fields: dict[str, Any] = {}

    for prop_name, prop_schema in properties.items():
        if prop_name in hidden:
            continue

        # ``type`` is not required to be a string: ``{"type": ["string",
        # "null"]}`` is legal JSON Schema (it is what zod-to-json-schema emits
        # for .nullable()), and it may be absent entirely when the schema uses
        # anyOf. Both are unhashable-or-missing rather than scalar, so this
        # tests the string case explicitly instead of indexing _TYPE_MAP with
        # whatever the server sent -- a dict lookup on a list raises TypeError,
        # which would propagate all the way out of the agent's constructor.
        json_type = prop_schema.get("type")
        field_type: type = str
        if isinstance(json_type, str) and json_type in _TYPE_MAP:
            field_type = _TYPE_MAP[json_type]
        else:
            logger.debug(
                "MCP tool %s: argument %r has JSON type %r, which is not a "
                "scalar this loader can express; using str (pass structured "
                "payloads as JSON strings)",
                tool_name,
                prop_name,
                json_type,
            )
        description = prop_schema.get("description", "")

        if prop_name in required:
            fields[prop_name] = (field_type, Field(..., description=description))
        else:
            default = prop_schema.get("default", None)
            fields[prop_name] = (
                field_type,
                Field(default=default, description=description),
            )

    if not fields:
        return None

    return create_model(f"{tool_name}_args", **fields, __base__=BaseModel)


def load_mcp_tools(
    client: Any,
    *,
    hidden_args: HiddenArgs | None = None,
    gate: ToolGate | None = None,
) -> list[StructuredTool]:
    """List an MCP server's tools and wrap each as a LangChain ``StructuredTool``.

    Args:
        client: An MCP client exposing ``list_tools`` and ``call_tool_sync``.
            A falsy client yields an empty list, mirroring the skip-MCP path.
        hidden_args: Optional callable returning kwargs that are injected into
            every tool call and **stripped** from the generated ``args_schema``,
            so the LLM never sees them.

            Its **key set is captured once, here**, because a schema cannot be
            re-stripped mid-conversation; only the **values** are re-read on
            every call, so a late-bound value (e.g. the conversation's current
            canvas id) is picked up without rebuilding the tools. A key that
            only appears later therefore stays visible in the LLM-facing schema
            and is silently overwritten at call time -- keep the key set fixed.

            It is also called during this function, i.e. at agent-construction
            time, so it must be safe to call before any turn has run.
        gate: Optional per-call veto, consulted with ``(tool_name, kwargs)``
            **after** ``hidden_args`` has been applied, so it judges the call as
            it would actually be sent. Returning a string aborts the call and
            hands that string back to the model as the tool result; returning
            ``None`` lets it through. Used to put printer actions behind a human
            confirmation (:mod:`src.tools.print_confirmation`); the server is
            never contacted for a vetoed call.

    Returns:
        One ``StructuredTool`` per tool the server advertises.
    """
    if not client:
        return []

    mcp_tools = _list_tools_sync(client)
    hidden = frozenset(hidden_args()) if hidden_args else frozenset()

    tools: list[StructuredTool] = []
    for mcp_tool in mcp_tools:
        # Create a wrapper function for this specific tool
        def make_tool_func(tool_name: str) -> Callable[..., str]:
            def call_tool(**kwargs: Any) -> str:
                if hidden_args:
                    # Late-bound: re-read on every call, and let the injected
                    # values win so a hallucinated argument cannot redirect the
                    # call.
                    kwargs = {**kwargs, **hidden_args()}
                logger.debug(
                    f"call_tool wrapper called for '{tool_name}' with kwargs: {kwargs}"
                )
                if gate is not None:
                    refusal = gate(tool_name, kwargs)
                    if refusal is not None:
                        logger.info("Tool '%s' held for confirmation", tool_name)
                        return refusal
                return call_mcp_tool_sync(client, tool_name, **kwargs)

            return call_tool

        tools.append(
            StructuredTool.from_function(
                func=make_tool_func(mcp_tool.name),
                name=mcp_tool.name,
                description=mcp_tool.description or f"MCP tool: {mcp_tool.name}",
                args_schema=_build_args_schema(
                    mcp_tool.name, mcp_tool.input_schema, hidden
                ),
            )
        )

    return tools
