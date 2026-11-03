#!/bin/bash
# Standalone script to run the Prusa MCP Server

# Exit on error
set -e

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Change to project directory
cd "$PROJECT_DIR"

# Load environment variables if .env exists
if [ -f .env ]; then
    echo "Loading environment from .env file..."
    # Source the .env in a POSIX-compatible way and export all variables.
    # Using `set -a` ensures variables defined in the file are exported to the environment.
    # This is more robust than parsing with xargs which can fail on comments or complex values.
    set -a
    . .env
    set +a
fi

# Default values.
#
# These must be *exported*, not just set: `server.py`'s main() takes no arguments
# and reads PRUSA_MCP_HOST/PRUSA_MCP_PORT from the environment, ignoring argv
# entirely. Passing them positionally (as this script used to) left the server on
# its own bare fallback of 8000 whenever .env did not define PRUSA_MCP_PORT --
# so the banner below advertised 8765 while the server actually bound 8000, and
# 8000 is the port MMORE occupies. The `set -a` block above already exports
# anything that came from .env; this covers the defaults applied here.
#
# Loopback, not 0.0.0.0: this script runs the server on the host itself, and the
# server has no authentication (the print confirmation lives in the chatbot), so
# every interface would let any machine on the network drive the printer. The
# Docker image keeps server.py's 0.0.0.0, which is inside the container, and
# compose publishes it on loopback (PRUSA_MCP_BIND).
export PRUSA_MCP_HOST="${PRUSA_MCP_HOST:-127.0.0.1}"
export PRUSA_MCP_PORT="${PRUSA_MCP_PORT:-8765}"

echo "=========================================="
echo "Starting Prusa MCP Server"
echo "=========================================="
echo "Host: $PRUSA_MCP_HOST"
echo "Port: $PRUSA_MCP_PORT"
echo "=========================================="

# Run the server
python -m prusa_mcp_server.server
