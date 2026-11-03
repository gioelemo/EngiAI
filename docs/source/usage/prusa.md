# Prusa 3D Printer Integration

The Prusa Agent enables control of Prusa 3D printers through Prusa Connect, allowing you to print designs directly from the EngiAI.

## Overview

The Prusa Agent communicates with Prusa Connect via an MCP (Model Context Protocol) server, providing tools for:
- Listing available printers and their status, jobs, files and storage
- Slicing an STL into G-code locally with PrusaSlicer (installed in the server's image)
- Uploading G-code to a printer through Prusa Connect, and optionally starting the print
- Pausing, resuming and stopping prints, and other printer commands
- Deleting files from printer storage

## Prerequisites

- Prusa printer linked to a Prusa Connect account
- A host machine with a **graphical desktop session** (the one-time login
  opens a small native webview window). On Linux hosts, `pywebview` also
  needs system WebKit2GTK — on Debian/Ubuntu:
  `sudo apt install gir1.2-webkit2-4.1 libgirepository1.0-dev`.
- MCP server — installed as a pip dependency from git
  (`prusa-mcp @ git+https://github.com/gioelemo/prusa-mcp.git@3ad22b143a02d6a3d25da262667a47bf3d06064b`,
  pinned to a commit), declared in
  `services/prusa_mcp_server/requirements-mcp.txt`. No submodule
  initialization is required; `services/prusa_mcp_server/run.sh` and the
  `prusa-mcp-server` Docker image install it automatically.

## Setup

### 1. Authenticate with Prusa Account (one-time, on the host)

`prusa-mcp` authenticates to Prusa Connect via **OAuth2 Authorization Code + PKCE**
against `account.prusa3d.com`, reusing the same public OAuth client id that
the PrusaSlicer desktop app ships with. There are no credentials in `.env`:
you log in once through a native webview window and the server persists
refresh tokens to a file on a mounted volume.

From the repo root, run:

```bash
make prusa-login
```

This opens a small native window showing the Prusa Account login page. You
sign in (SSO, 2FA, passkeys — whatever you normally use); the window closes
automatically the moment Prusa Account finishes authorizing the client, and
the resulting tokens are written to `./data/prusa_tokens.json` (mode `0600`).
That file is bind-mounted into the `prusa-mcp-server` container at
`/app/data/prusa_tokens.json` and the server refreshes access tokens in
place from then on.

Under the hood, Prusa Account completes the flow by redirecting to
`prusaslicer://login?code=...` — the custom URL scheme that PrusaSlicer
registers with the OS. The embedded webview intercepts that navigation
before the OS can dispatch it, so you never see PrusaSlicer pop up (even
if you have it installed) and no paste-back is required.

You only need to re-run `make prusa-login` if you revoke the app in your Prusa
Account dashboard or delete the token file.

The chatbot deliberately does not expose the MCP server's `connect_login` tool.
Students can use the printer tools but cannot submit Prusa credentials through
the chat. If token refresh ever fails, an administrator must repeat the host-side
login above.

### 2. Docker Deployment (Recommended)

Once tokens exist on disk, start the stack:

```bash
./docker-compose-wrapper.sh up -d    # or: make docker-up
```

This starts:
- **Chatbot container**: Main application
- **PostgreSQL container**: Database
- **Prusa MCP Server**: Prusa Connect integration (reads tokens from `./data/prusa_tokens.json`)
- **MMORE RAG service**: Document retrieval (port 8000)
- **Canvas MCP server**: The chat whiteboard (`127.0.0.1:8766`)

### 3. Configuration

The chatbot only needs to know where the MCP server lives:

```bash
# MCP Configuration
SKIP_MCP=false
PRUSA_MCP_URL=http://prusa-mcp-server:8765  # For Docker
# PRUSA_MCP_URL=http://localhost:8765        # For local MCP server
```

And the MCP server only needs the token file path (already set in
`docker-compose.yml`):

```bash
PRUSA_TOKEN_FILE=/app/data/prusa_tokens.json
```

No `PRUSA_EMAIL`, `PRUSA_PASSWORD`, `HEADLESS`, or Playwright variables are
used any more — delete them from your local `.env` if they are still there.

(prusa-transport-security)=
### Transport security (`PRUSA_MCP_ALLOWED_HOSTS`)

The server has no authentication: it acts with the stored OAuth token for
whoever reaches it, and EngiAI's print confirmation lives in the chatbot, so a
client talking to the port directly skips it. What keeps other machines out is
where the port listens. `docker-compose.yml` publishes it on `127.0.0.1` only
(`PRUSA_MCP_BIND`), and `run.sh` binds `127.0.0.1` (`PRUSA_MCP_HOST`). Set
either to `0.0.0.0` only to serve a chatbot on another machine.

The SSE transport also checks a Host-header allowlist. That is DNS-rebinding
protection, not access control, because any client can send an allowed Host.
By default it is `localhost`, `127.0.0.1` and `prusa-mcp-server`, each in bare
and `:PORT` form, which covers local use and the Docker service name.

`PRUSA_MCP_ALLOWED_HOSTS` **replaces** that list rather than extending it:

```bash
# Comma-separated. Include the :PORT forms as well as the bare names.
PRUSA_MCP_ALLOWED_HOSTS=localhost,localhost:8765,my-host.local,my-host.local:8765
```

The un-namespaced `MCP_ALLOWED_HOSTS` is still read, and warns. Prefer the
namespaced name: the old one is picked up by every MCP server in the stack,
so a single value would be applied to both this server and the canvas server
and each would answer the other's hostname with HTTP 421.

```{warning}
Widen this only to a host you control, and list hosts explicitly, never a
wildcard. If you also publish the port beyond loopback, every machine that can
reach it can drive the printer without the confirmation step.
```

### Disabling Prusa Integration

If you don't need 3D printing features, disable MCP when running the app
outside Docker (`make run-ui`):

```bash
SKIP_MCP=true
```

This turns off the whiteboard canvas as well; `SKIP_CANVAS=true` turns off only
the canvas. Under Docker Compose the value in `.env` has no effect:
`docker-compose.yml` sets `SKIP_MCP=false` for the chatbot and starts the Prusa
MCP server with the rest of the stack.

## Using the Prusa Agent

### Listing Printers

Ask the assistant to show available printers:

```
Show my Prusa printers
```

The agent will return a list of your connected printers with their status.

### Printing a Design

Printing needs a PrusaSlicer config bundle that selects the printer, filament and
print settings: in PrusaSlicer, **File → Export → Export Config**, saved under
`outputs/` (for example `outputs/mk4.ini`) so the Prusa MCP container can read it.

```
Slice outputs/beam.stl with outputs/mk4.ini and print it on my MK4
```

The agent will:
1. Find the printer's UUID with `get_printers`
2. Call `slice_and_print`, which slices the STL locally, uploads the G-code through
   Prusa Connect and starts the print
3. Stop and wait for you: the call is held, and a card in the chat shows the exact
   tool and arguments with **✅ Confirm and run** and **✖️ Cancel**. A card that
   would start a print says so in red. Nothing reaches the printer before you confirm.
4. After you confirm, repeat the same call, which now goes through, and report the result

An approval covers that one call only, and a request or an approval left unused
expires after five minutes. Slicing alone (`slice_stl`, without an `output_path`)
needs no confirmation; uploading (`upload_gcode`), printer commands and file
deletion always do.

### Checking Printer Status

```
What's the status of my Prusa printer?
```

Returns information about:
- Printer state (idle, printing, paused, etc.)
- Current print job (if any)
- Print progress
- Estimated time remaining

### Uploading Files

Upload sliced G-code to a printer without starting it (`upload_gcode`, which
also waits for your confirmation):

```
Upload outputs/beam.bgcode to my MK4 without printing
```

### Managing Files

List the files in a printer's storage:

```
Show the files on my MK4
```

Delete a file (`delete_printer_file`, after your confirmation):

```
Delete old-design.bgcode from my MK4
```

## Workflow Example

Here's a complete workflow from design to print:

```
User: Create an optimized 2D beam design with 35% material
Assistant: [Runs optimization using EngiBench]

User: Export that to STL with 10mm height
Assistant: [Generates STL file in outputs/ directory]

User: Slice it with outputs/mk4.ini and print it on my Prusa MK4
Assistant: [Asks for confirmation: a card shows slice_and_print and its arguments]

User: [Clicks ✅ Confirm and run]
Assistant: [Slices the STL, uploads the G-code through Prusa Connect, starts the
  print and reports the uploaded file]
```

## Advanced Usage

### Specifying Printer by Name

If you have multiple printers:

```
Print design.stl on "Workshop MK3S+"
```

### Print Settings

Print settings come from the config bundle passed to the slicer, not from Prusa
Connect. To change them, edit the profile in PrusaSlicer and export the bundle again.
To review the G-code before printing, slice and upload without starting:

```
Slice outputs/beam.stl with outputs/mk4.ini and upload it to my MK4 without printing
```

### Monitoring Prints

Check print progress:

```
How's my print going?
```

Or for a specific printer:

```
Status of my MK4 printer
```

## MCP Server Architecture

The MCP server acts as a bridge between the EngiAI and Prusa Connect:

![Prusa MCP bridge](../../../assets/diagrams/prusa_bridge.svg)

### Running MCP Server Standalone

For local development:

```bash
# Start MCP server
./services/prusa_mcp_server/run.sh

# Or via Make
make run-mcp
```

Then configure the main app:

```bash
export SKIP_MCP=false
export PRUSA_MCP_URL=http://localhost:8765
streamlit run src/ui/streamlit_app.py
```

## Troubleshooting

### MCP Connection Failed

**Check MCP server is running**:
```bash
# Docker
./docker-compose-wrapper.sh ps prusa-mcp-server

# Test endpoint
curl http://localhost:8765/sse
```

**Solutions**:
1. Verify `SKIP_MCP=false` in `.env`
2. Check `PRUSA_MCP_URL` is correct
3. Recreate the chatbot so it reconnects to the MCP server:
   ```bash
   ./docker-compose-wrapper.sh up -d --force-recreate --no-deps chatbot   # not "restart": on macOS it breaks the SSH-agent socket mount
   ```

### Not Authenticated / Login Failed

**Symptoms**: Prusa tools return `Not authenticated` or `Stored tokens are missing a refresh_token`.

**Solutions**:
1. Re-run `make prusa-login` on the host to refresh `./data/prusa_tokens.json`.
2. Verify the token file exists and is mounted into the container:
   ```bash
   ls -l ./data/prusa_tokens.json
   docker compose exec prusa-mcp-server ls -l /app/data/prusa_tokens.json
   ```
3. If the refresh token has been revoked (e.g. you changed your Prusa Account
   password or removed the authorized app), delete `./data/prusa_tokens.json`
   and run `make prusa-login` again.
4. For headless hosts (no graphical session), `make prusa-login` cannot show
   the webview window. Run the login on a desktop host instead — macOS,
   Windows, or Linux with X11/Wayland — and copy the resulting
   `./data/prusa_tokens.json` across. On Linux, if the window fails to open
   with an error about `gi` / `webkit2`, install
   `gir1.2-webkit2-4.1 libgirepository1.0-dev` (or the equivalent for your
   distribution).

### Printer Not Found

**Solutions**:
- Check printer is connected to Prusa Connect
- Verify printer is online
- Try specifying printer name exactly as shown in Prusa Connect

### File Upload Failed

**Common causes**:
- `STL not found` / `Config bundle not found`: the path is not visible inside the
  Prusa MCP container, which sees only `./outputs` (as `/app/outputs`) and `./data`
- `Slicing failed: ...`: PrusaSlicer rejected the model or the profile; the message
  carries its output
- `Could not determine team_id`: set `PRUSA_TEAM_ID` in `.env` (it is the id in the
  Connect upload URL, `/app/users/teams/<TEAM_ID>/uploads`)
- `Not authenticated`: an administrator runs `make prusa-login` on the host

**Check the files are where the container looks**:
```bash
ls -lh outputs/*.stl outputs/*.ini
docker compose exec prusa-mcp-server ls -l /app/outputs
```

### Print Job Won't Start

**Checklist**:
- ✅ You confirmed the card in the chat (an unconfirmed call sends nothing)
- ✅ Printer is idle (not printing, paused, or in error state)
- ✅ File was uploaded successfully
- ✅ No printer dialog is blocking it: one (such as an unfinished self-test) is
  reported, not dismissed, so clear it on the printer
- ✅ Printer has filament loaded
- ✅ Print bed is clear

## Security Considerations

1. **Token File**: `./data/prusa_tokens.json` is a bearer credential for your
   Prusa Account — it is written with mode `0600` and must never be committed
   to git. `data/prusa_tokens.json` is already in `.gitignore`.
2. **No Passwords On Disk**: Your Prusa Account email and password are never
   stored locally; they are only ever entered on `account.prusa3d.com` during
   the one-time webview login.
3. **Public OAuth Client + PKCE**: Authentication uses the public PrusaSlicer
   OAuth client with PKCE, redirecting to the `prusaslicer://login` URL scheme
   inside an embedded webview we control. There is no client secret to leak,
   and the authorization code is bound to a per-login verifier.
4. **Revoking Access**: To revoke the MCP server's access, sign in to
   `account.prusa3d.com`, remove the authorized application, and delete
   `./data/prusa_tokens.json`.
5. **MCP Server**: Published on `127.0.0.1:8765` only. It has no authentication
   and the print confirmation lives in the chatbot, so keep it off other
   interfaces unless a chatbot on another machine needs it — see
   [Transport security](prusa-transport-security).
6. **Network**: Use HTTPS for production deployments.

## Limitations

- Only supports Prusa printers with Prusa Connect
- Requires internet connection for cloud Prusa Connect
- Print settings come from an exported PrusaSlicer config bundle
- Every action that moves hardware or deletes files waits for your confirmation in the chat

## Best Practices

1. **Test prints**: Start with small test prints to verify setup
2. **File naming**: Use descriptive names for uploaded files
3. **Clean up**: Regularly delete old files from printer storage
4. **Monitor first print**: Watch the first layer of new designs
5. **Backup designs**: Keep local copies of all STL files

## Further Reading

- [Prusa Connect Documentation](https://help.prusa3d.com/guide/prusa-connect_245530)
- [MCP Server Code](https://github.com/gioelemo/EngiAI/tree/main/services/prusa_mcp_server)
- [Docker Deployment](../docker_deployment.md)
- [Architecture Overview](../architecture.md)

## Next Steps

- [Agent Documentation](agents.md) - Learn about other agents
- [Tool Reference](tools.md) - Explore available tools
- [Configuration Guide](../configuration.md) - Environment variables
