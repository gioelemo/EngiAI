"""Tests for the shared MCP tool loader.

Covers the two things ``PrusaAgent``'s own suite could not reach (it always runs
with ``SKIP_MCP=true``, so no tool ever loads): the JSON-schema -> pydantic
mapping, and the hidden-argument mechanism the canvas agent depends on.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.tools.mcp_tools import (
    _build_args_schema,
    call_mcp_tool_sync,
    load_mcp_tools,
)


def _tool(name="draw_elements", schema=None, description="Draw things."):
    """A stand-in for an MCP SDK ``Tool`` (only the attributes we read)."""
    return SimpleNamespace(name=name, description=description, input_schema=schema)


def _client(tools):
    """A stand-in MCP client whose ``list_tools`` resolves to ``tools``."""
    client = MagicMock()

    async def _list_tools():
        return tools

    client.list_tools = _list_tools
    client.call_tool_sync.return_value = "ok"
    return client


CANVAS_SCHEMA = {
    "properties": {
        "elements": {"title": "Elements", "type": "string"},
        "mode": {"title": "Mode", "type": "string", "default": "append"},
        "canvas_id": {"title": "Canvas Id", "type": "string", "default": "default"},
        "source": {"title": "Source", "type": "string", "default": "agent"},
    },
    "required": ["elements"],
    "type": "object",
}


# --------------------------------------------------------------------------
# call_mcp_tool_sync
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_call_mcp_tool_sync_without_client():
    assert call_mcp_tool_sync(None, "anything") == "MCP client not initialized"


@pytest.mark.unit
def test_call_mcp_tool_sync_forwards_kwargs():
    client = MagicMock()
    client.call_tool_sync.return_value = "done"

    assert call_mcp_tool_sync(client, "draw_elements", elements="[]") == "done"
    client.call_tool_sync.assert_called_once_with("draw_elements", elements="[]")


# --------------------------------------------------------------------------
# schema mapping
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_scalar_types_map_to_python_types():
    schema = _build_args_schema(
        "t",
        {
            "properties": {
                "s": {"type": "string"},
                "i": {"type": "integer"},
                "f": {"type": "number"},
                "b": {"type": "boolean"},
            },
            "required": ["s", "i", "f", "b"],
        },
        frozenset(),
    )
    assert schema is not None
    annotations = {n: f.annotation for n, f in schema.model_fields.items()}
    assert annotations == {"s": str, "i": int, "f": float, "b": bool}


@pytest.mark.unit
def test_non_scalar_types_collapse_to_str():
    """Arrays and objects are not expressible -- this is the documented limit."""
    schema = _build_args_schema(
        "t",
        {
            "properties": {
                "arr": {"type": "array", "items": {"type": "string"}},
                "obj": {"type": "object"},
            },
            "required": [],
        },
        frozenset(),
    )
    assert schema is not None
    assert schema.model_fields["arr"].annotation is str
    assert schema.model_fields["obj"].annotation is str


@pytest.mark.unit
@pytest.mark.parametrize(
    ("label", "prop"),
    [
        # Legal JSON Schema, and what zod-to-json-schema emits for .nullable().
        # A dict lookup keyed on this raises TypeError: unhashable type: 'list'.
        ("union", {"type": ["string", "null"]}),
        # anyOf schemas (what pydantic v2 emits for Optional[str]) carry no
        # "type" key at all.
        ("anyof", {"anyOf": [{"type": "string"}, {"type": "null"}]}),
        ("missing_type", {"description": "no type key"}),
    ],
)
def test_exotic_type_declarations_degrade_to_str(label, prop):
    """Must not raise: one odd argument would otherwise kill all tool loading.

    ``_build_args_schema`` is called from ``load_mcp_tools`` inside an agent's
    ``__init__``, so an exception here propagates out of ``SupervisorAgent()``
    and takes the whole app down -- not just the one tool.
    """
    schema = _build_args_schema("t", {"properties": {label: prop}}, frozenset())
    assert schema is not None
    assert schema.model_fields[label].annotation is str


@pytest.mark.unit
def test_a_union_typed_argument_does_not_break_loading_the_whole_server():
    """End-to-end shape of the same hazard, through the public entry point."""
    schema = {
        "properties": {
            "ok": {"type": "string"},
            "nullable": {"type": ["string", "null"]},
        },
        "required": ["ok"],
    }
    tools = load_mcp_tools(_client([_tool(schema=schema), _tool(name="other")]))

    assert [t.name for t in tools] == ["draw_elements", "other"]
    assert tools[0].args_schema is not None
    assert tools[0].args_schema.model_fields["nullable"].annotation is str


@pytest.mark.unit
def test_defaults_and_requiredness_are_preserved():
    schema = _build_args_schema("t", CANVAS_SCHEMA, frozenset())
    assert schema is not None
    assert schema.model_fields["elements"].is_required()
    assert not schema.model_fields["mode"].is_required()
    assert schema.model_fields["mode"].default == "append"


@pytest.mark.unit
@pytest.mark.parametrize("schema", [None, {}, {"properties": {}}])
def test_unusable_schema_yields_none(schema):
    assert _build_args_schema("t", schema, frozenset()) is None


@pytest.mark.unit
def test_schema_is_none_when_every_property_is_hidden():
    """StructuredTool then infers from the wrapper signature instead."""
    hidden = frozenset({"canvas_id"})
    assert (
        _build_args_schema(
            "t", {"properties": {"canvas_id": {"type": "string"}}}, hidden
        )
        is None
    )


# --------------------------------------------------------------------------
# hidden args
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_hidden_args_are_stripped_from_the_llm_facing_schema():
    tools = load_mcp_tools(
        _client([_tool(schema=CANVAS_SCHEMA)]),
        hidden_args=lambda: {"canvas_id": "c1", "source": "agent"},
    )
    fields = tools[0].args_schema.model_fields
    assert "canvas_id" not in fields
    assert "source" not in fields
    assert set(fields) == {"elements", "mode"}


@pytest.mark.unit
def test_hidden_args_are_injected_at_call_time():
    client = _client([_tool(schema=CANVAS_SCHEMA)])
    tools = load_mcp_tools(
        client, hidden_args=lambda: {"canvas_id": "c1", "source": "agent"}
    )

    tools[0].invoke({"elements": "[]"})

    # ``mode`` rides along because the generated pydantic model carries the
    # schema default -- the server would apply the same value anyway.
    client.call_tool_sync.assert_called_once_with(
        "draw_elements",
        elements="[]",
        mode="append",
        canvas_id="c1",
        source="agent",
    )


@pytest.mark.unit
def test_hidden_args_are_late_bound():
    """The canvas id changes between turns; the tools are built once."""
    client = _client([_tool(schema=CANVAS_SCHEMA)])
    holder = {"canvas_id": "chat-1"}
    tools = load_mcp_tools(client, hidden_args=lambda: dict(holder))

    tools[0].invoke({"elements": "[]"})
    holder["canvas_id"] = "chat-2"
    tools[0].invoke({"elements": "[]"})

    seen = [c.kwargs["canvas_id"] for c in client.call_tool_sync.call_args_list]
    assert seen == ["chat-1", "chat-2"]


@pytest.mark.unit
def test_injected_values_win_over_hallucinated_arguments():
    """A model that invents a canvas_id must not redirect the write."""
    client = _client([_tool(schema=CANVAS_SCHEMA)])
    tools = load_mcp_tools(client, hidden_args=lambda: {"canvas_id": "real"})

    # Called through .func rather than .invoke: canvas_id is stripped from the
    # args schema, so invoke() would reject it before the wrapper ever runs --
    # and the wrapper is exactly what is under test here.
    func = tools[0].func
    assert func is not None
    func(elements="[]", canvas_id="hallucinated")

    assert client.call_tool_sync.call_args.kwargs["canvas_id"] == "real"


@pytest.mark.unit
def test_without_hidden_args_nothing_is_stripped_or_injected():
    client = _client([_tool(schema=CANVAS_SCHEMA)])
    tools = load_mcp_tools(client)

    assert set(tools[0].args_schema.model_fields) == {
        "elements",
        "mode",
        "canvas_id",
        "source",
    }
    tools[0].invoke({"elements": "[]"})
    client.call_tool_sync.assert_called_once_with(
        "draw_elements",
        elements="[]",
        mode="append",
        canvas_id="default",
        source="agent",
    )


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_falsy_client_yields_no_tools():
    assert load_mcp_tools(None) == []


@pytest.mark.unit
def test_tool_metadata_is_carried_over():
    tools = load_mcp_tools(_client([_tool(schema=CANVAS_SCHEMA)]))
    assert tools[0].name == "draw_elements"
    assert tools[0].description == "Draw things."


@pytest.mark.unit
def test_missing_description_falls_back_to_a_placeholder():
    tools = load_mcp_tools(_client([_tool(description=None)]))
    assert tools[0].description == "MCP tool: draw_elements"


@pytest.mark.unit
def test_each_tool_closes_over_its_own_name():
    """Guards the classic late-binding-in-a-loop bug."""
    client = _client([_tool(name="a"), _tool(name="b")])
    tools = load_mcp_tools(client)

    for tool in tools:
        assert tool.func is not None
        tool.func()

    called = [c.args[0] for c in client.call_tool_sync.call_args_list]
    assert called == ["a", "b"]


@pytest.mark.unit
def test_client_is_disconnected_when_listing_fails():
    client = MagicMock()
    disconnected = []

    async def _list_tools():
        raise RuntimeError("server down")

    async def _disconnect():
        disconnected.append(True)

    client.list_tools = _list_tools
    client.disconnect = _disconnect

    with pytest.raises(RuntimeError, match="server down"):
        load_mcp_tools(client)
    assert disconnected == [True]


def _drive(coro):
    """Run a coroutine that never awaits anything real, without an event loop.

    Deliberately not ``asyncio.run``: ``tests/test_prusa_mcp/test_client.py``
    calls ``nest_asyncio.apply()`` at import time, which monkey-patches asyncio
    process-wide. Depending on collection order that patch may or may not be in
    effect here, and a test whose behaviour flips with ``-m`` selection is worse
    than no test. Driving the coroutine by hand is order-independent.
    """
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    coro.close()
    raise AssertionError("coroutine suspended on a real await")


def _running_loop_stub():
    """A loop that reports itself as running but can still drive a coroutine.

    Mimics what ``nest_asyncio.apply`` buys us: ``run_until_complete`` works on
    an already-running loop. A real loop cannot be used here because its
    ``_check_running`` guard raises the moment ``is_running`` is patched True.
    """
    loop = MagicMock()
    loop.is_closed.return_value = False
    loop.is_running.return_value = True
    loop.run_until_complete.side_effect = _drive
    return loop


@pytest.mark.unit
def test_nest_asyncio_is_applied_when_a_loop_is_already_running():
    """Replaces the vacuous assertion that used to live in test_prusa_agent.py.

    Streamlit constructs agents from inside a running loop; without
    nest_asyncio, ``run_until_complete`` on it would raise.
    """
    loop = _running_loop_stub()

    with (
        patch("src.tools.mcp_tools.NEST_ASYNCIO_AVAILABLE", True),
        patch("src.tools.mcp_tools.nest_asyncio") as mock_nest,
        patch("asyncio.get_event_loop", return_value=loop),
    ):
        tools = load_mcp_tools(_client([_tool()]))

    mock_nest.apply.assert_called_once_with(loop)
    assert [t.name for t in tools] == ["draw_elements"]


@pytest.mark.unit
def test_thread_pool_fallback_when_nest_asyncio_is_unavailable():
    """Without nest_asyncio the load is pushed onto its own thread and loop.

    ``asyncio.run`` is stubbed for the same reason ``_drive`` exists: once
    ``nest_asyncio.apply()`` has run anywhere in the process, the real
    ``asyncio.run`` misbehaves in a worker thread, which made this assertion
    depend on test collection order.
    """
    loop = _running_loop_stub()

    with (
        patch("src.tools.mcp_tools.NEST_ASYNCIO_AVAILABLE", False),
        patch("asyncio.get_event_loop", return_value=loop),
        patch("asyncio.run", _drive),
    ):
        tools = load_mcp_tools(_client([_tool()]))

    loop.run_until_complete.assert_not_called()
    assert [t.name for t in tools] == ["draw_elements"]
