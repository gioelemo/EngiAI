# Dockerfile for the Excalidraw canvas MCP server
# Python version — keep default in sync with .python-version.
ARG PYTHON_VERSION=3.13
FROM python:${PYTHON_VERSION}-slim

WORKDIR /app

# No apt layer here, unlike the Prusa server: that one needs git so pip can
# clone prusa-mcp from GitHub, whereas this server's tools live in this
# directory and every dependency comes from PyPI as a wheel.

# Copy the MCP server
COPY services/excalidraw_mcp_server /app/excalidraw_mcp_server
COPY services/excalidraw_mcp_server/requirements-mcp.txt /app/

RUN pip install --no-cache-dir -r requirements-mcp.txt

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# The port is declared once, here, and everything else derives from it, so the
# server, EXPOSE and the healthcheck cannot disagree. `docker run -e
# CANVAS_MCP_PORT=…` still overrides all three at once.
ENV CANVAS_MCP_PORT=8766

# Scenes survive a restart when this is a mounted volume; unset means
# memory-only, which is a supported way to run.
ENV CANVAS_STATE_DIR=/app/data/canvas

EXPOSE ${CANVAS_MCP_PORT}

# A TCP connect rather than an HTTP GET, matching the Prusa server: /sse is a
# stream so a GET blocks until timeout, and the SDK's DNS-rebinding protection
# answers 421 unless the Host header matches an allowed entry exactly. The port
# is read at probe time so an override reaches the healthcheck too.
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import os, socket; s=socket.socket(); s.settimeout(5); s.connect(('127.0.0.1', int(os.environ['CANVAS_MCP_PORT']))); s.close()" || exit 1

# Run as a script, not `python -m`, to avoid the sys.modules RuntimeWarning.
CMD ["python", "/app/excalidraw_mcp_server/run_server.py"]
