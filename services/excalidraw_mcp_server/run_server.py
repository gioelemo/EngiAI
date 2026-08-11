#!/usr/bin/env python3
"""
Entry point script for the Excalidraw canvas MCP server.

Runs as a direct script rather than `python -m`, which would emit a
RuntimeWarning about the module already being in sys.modules.
"""

if __name__ == "__main__":
    from excalidraw_mcp_server.server import main

    main()
