#!/bin/bash
# Standalone script to run the Excalidraw canvas MCP server

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

if [ -f .env ]; then
    echo "Loading environment from .env file..."
    set -a
    . .env
    set +a
fi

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
