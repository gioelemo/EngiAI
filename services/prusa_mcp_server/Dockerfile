# Dockerfile for Prusa MCP Server
# Python version — keep default in sync with .python-version.
ARG PYTHON_VERSION=3.13
FROM python:${PYTHON_VERSION}-slim

WORKDIR /app

# System dependencies.
# prusa-mcp authenticates via OAuth2 Bearer tokens (no browser automation), so no
# Playwright / Chromium is required; git is needed so pip can clone prusa-mcp from
# GitHub.
#
# prusa-slicer is what `slice_stl` / `slice_and_print` shell out to -- server.py
# resolves PRUSASLICER_CLI, default "prusa-slicer", which is exactly the binary
# Debian installs. Without it those tools raise "PrusaSlicer CLI not found" and
# the container cannot slice at all.
#
# It is not free: Debian ships one binary for GUI and CLI, so this pulls the
# wxWidgets/GTK/GL stack -- 258 packages. --no-install-recommends keeps it to the
# hard dependencies. There is no headless-only package to prefer instead.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    prusa-slicer \
    && rm -rf /var/lib/apt/lists/*

# Copy the MCP server wrapper
COPY services/prusa_mcp_server /app/prusa_mcp_server
COPY services/prusa_mcp_server/requirements-mcp.txt /app/

# Install Python dependencies (prusa-mcp installed via pip from GitHub)
RUN pip install --no-cache-dir -r requirements-mcp.txt

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# The port is declared once, here, and everything else derives from it.
#
# server.py falls back to 8000 when PRUSA_MCP_PORT is unset, while this image
# exposes and probes 8765 -- so a bare `docker run` used to bind 8000 and then
# fail a healthcheck pointed at 8765. Setting it as an image default makes the
# server, EXPOSE and the healthcheck agree, and `docker run -e PRUSA_MCP_PORT=…`
# still overrides all three at once.
ENV PRUSA_MCP_PORT=8765

# Expose port
EXPOSE ${PRUSA_MCP_PORT}

# Health check.
#
# A TCP connect rather than an HTTP GET: prusa-mcp v2 dropped httpx for httpx2,
# so the old `import httpx` check would fail on every probe. Requesting /sse is
# awkward anyway -- it is a stream, so a GET blocks until timeout -- and the
# SDK's DNS-rebinding protection answers 421 unless the Host header exactly
# matches an allowed entry. This mirrors the check in docker-compose.yml, which
# overrides this one when running under compose.
#
# The port is read at probe time rather than baked in, so an override reaches
# the healthcheck too.
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import os, socket; s=socket.socket(); s.settimeout(5); s.connect(('127.0.0.1', int(os.environ['PRUSA_MCP_PORT']))); s.close()" || exit 1

# Run the server as a script (not as a module to avoid RuntimeWarning)
CMD ["python", "/app/prusa_mcp_server/run_server.py"]
