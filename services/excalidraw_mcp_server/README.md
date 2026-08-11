# Excalidraw Canvas MCP Server

An MCP server that holds a whiteboard scene per conversation and exposes five
tools for drawing on it. EngiAI's `ExcalidrawAgent` uses it to draw into the
Streamlit whiteboard the user is looking at; nothing about the server is
EngiAI-specific, so it also works from any MCP client.

## Why not `excalidraw/excalidraw-mcp`

Upstream is an MCP **App**, not a tool server. Its `create_view` returns only a
checkpoint id, and the drawing appears because an MCP-Apps-capable *host*
fetches a `ui://` resource and mounts Excalidraw in a sandboxed iframe over
postMessage JSON-RPC. Streamlit is not such a host, and EngiAI already has its
own Excalidraw component to drive — so what is worth borrowing is the element
schema, not the renderer. (Upstream's `package.json` declares MIT but the repo
ships no LICENSE file, so `CHEATSHEET.md` here is written from
`@excalidraw/excalidraw`'s own type definitions plus this server's semantics.)

## Layout

| File | Role |
|---|---|
| `scene.py` | `Scene` / `SceneStore`: validation, id assignment, LRU eviction, caps, persistence. **No `mcp` import.** |
| `tools.py` | The five tool bodies, each returning a JSON string. **No `mcp` import.** |
| `server.py` | `MCPServer` registration + `sse_app` + uvicorn. The only SDK-facing module. |
| `CHEATSHEET.md` | What `read_me()` returns. |
| `run_server.py` / `run.sh` | Local entry points. |
| `Dockerfile` / `requirements-mcp.txt` | Container. |

The split is deliberate: everything interesting is testable without the SDK, and
`tests/test_excalidraw_mcp/` needs no stubbing except for `test_server.py`.

## Tools

| Tool | Arguments | Returns |
|---|---|---|
| `read_me` | — | The element-format reference |
| `draw_elements` | `elements` (JSON array string), `mode` (`append`\|`replace`), `canvas_id`, `source` | `{ok, mode, added, total, ids, bounds}` |
| `get_canvas` | `include_elements`, `canvas_id` | `{count, types, bounds, version, updated_at, source, synced_from_ui_at, elements?}` |
| `delete_elements` | `ids` (comma-separated), `canvas_id` | `{ok, deleted, missing, total}` |
| `clear_canvas` | `canvas_id` | `{ok, cleared, total}` |

**Every argument is a scalar on purpose.** The loader that turns MCP tools into
LangChain tools (`src/tools/mcp_tools.py`) maps only scalar JSON types and
collapses everything else to `str`, so an array-typed argument would reach the
model as a string anyway — with a schema that lies about it. Taking `elements`
as a JSON string is the honest version, and it matches upstream's own
`create_view(elements: string)`.

`canvas_id` and `source` are **injected by the agent** via the `hidden_args`
hook in `src/tools/mcp_tools.py`: they are stripped from the schema the model
sees, and the injected values win over anything the model supplies, so it can
neither redirect a write to another conversation nor claim a sync that did not
happen.

That protection lives in the *agent*, though, not here. This server validates
`source` against `agent`/`user` but cannot tell who is calling — any client
holding the connection can pass either value, because there is no per-caller
authentication (see [Security posture](#security-posture)). `synced_from_ui_at`
is therefore only as trustworthy as the clients allowed to reach the port.

## Running

```bash
make run-canvas-mcp                 # local, port 8766
make docker-rebuild-canvas          # under compose
```

Drive it by hand:

```bash
npx @modelcontextprotocol/inspector   # point at http://localhost:8766/sse
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `CANVAS_MCP_HOST` / `CANVAS_MCP_PORT` | `0.0.0.0` / `8766` | Bind address and port |
| `CANVAS_MCP_ALLOWED_HOSTS` | see below | Host-header allowlist for the SSE transport |
| `CANVAS_STATE_DIR` | unset locally, `/app/data/canvas` in Docker | Where scenes are persisted; unset means memory-only |
| `CANVAS_MAX_SCENES` | `64` | LRU bound on concurrent canvases |
| `CANVAS_MAX_ELEMENTS` | `2000` | Per-canvas element cap |
| `CANVAS_MAX_BYTES` | `2000000` | Per-call payload cap |

`CANVAS_MCP_ALLOWED_HOSTS` **replaces** the default list rather than extending
it. The default is `localhost`, `127.0.0.1` and `excalidraw-mcp-server`, each in
bare and `:PORT` form — the SDK matches the Host header exactly, so those are
different entries and omitting the port-qualified form answers 421.

> The un-namespaced `MCP_ALLOWED_HOSTS` is deliberately **not** read here.
> Compose loads the whole `.env` into every service, so honouring it would mean
> one value applied to both this server and the Prusa one, each rejecting the
> other's hostname.

## Security posture

Compose publishes this on `127.0.0.1:8766` rather than every interface. Unlike
the printer server it accepts **writes to arbitrary canvas ids with no
authentication**, and nothing outside the machine needs to reach it.
Compose-internal traffic goes over the `engiai` network and is unaffected. If
you expose it deliberately, put something in front that authenticates.

## Notes

- Two browser sessions on the same conversation share a canvas and will
  overwrite each other. Correct-ish, but worth knowing.
- `get_canvas` reports `synced_from_ui_at`, which only moves when the UI pushes
  the user's drawing across (on "Send to Chat"). A null value means the agent is
  seeing only its own elements.
- Reads never create a canvas, and neither do `delete_elements` or
  `clear_canvas` on an id that has never been drawn on: an entry created that
  way would count towards `CANVAS_MAX_SCENES` and could evict a real drawing.
- **Eviction is a disk bound as well as a memory one.** Passing
  `CANVAS_MAX_SCENES` drops the least recently used canvas *and deletes its
  state file*, so with the default of 64 the 65th conversation permanently
  erases the first one's whiteboard. That is deliberate — otherwise the state
  directory grows without limit — but it means "scenes survive a restart" holds
  only for the most recent `CANVAS_MAX_SCENES` conversations. Durable
  per-conversation storage lives on the EngiAI side, not here. Raise the cap if
  you want a longer tail.
