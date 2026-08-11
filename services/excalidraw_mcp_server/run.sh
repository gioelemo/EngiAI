#!/bin/bash
# Standalone script to run the Excalidraw canvas MCP server

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

cd "$REPO_ROOT"

# The repo-root .env, which is what .env.example documents the CANVAS_*
# variables in. (The Prusa script sources services/.env instead -- a difference
# worth knowing about, since that one silently ignores the repo-root file.)
if [ -f .env ]; then
    echo "Loading environment from .env file..."
    set -a
    . .env
    set +a
fi

# Running run_server.py by path puts *its own directory* on sys.path, not the
# cwd, so `import excalidraw_mcp_server` would fail. The Docker image gets this
# from ENV PYTHONPATH=/app; locally it has to be set here.
export PYTHONPATH="$REPO_ROOT/services${PYTHONPATH:+:$PYTHONPATH}"

# These must be *exported*, not just set: server.py's main() takes no arguments
# and reads CANVAS_MCP_HOST/CANVAS_MCP_PORT from the environment, ignoring argv.
export CANVAS_MCP_HOST="${CANVAS_MCP_HOST:-0.0.0.0}"
export CANVAS_MCP_PORT="${CANVAS_MCP_PORT:-8766}"

echo "=========================================="
echo "Starting Excalidraw Canvas MCP Server"
echo "=========================================="
echo "Host: $CANVAS_MCP_HOST"
echo "Port: $CANVAS_MCP_PORT"
echo "State: ${CANVAS_STATE_DIR:-<memory only>}"
echo "=========================================="

python "$SCRIPT_DIR/run_server.py"
