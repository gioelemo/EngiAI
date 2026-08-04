# Dockerfile for Prusa MCP Server
# Python version — keep default in sync with .python-version.
ARG PYTHON_VERSION=3.13
FROM python:${PYTHON_VERSION}-slim

WORKDIR /app

# Minimal system dependencies.
# prusa-mcp now authenticates via OAuth2 Bearer tokens (no browser automation),
# so no Playwright / Chromium / X libraries are required — git is only needed
# so pip can clone prusa-mcp from GitHub.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy the MCP server wrapper
COPY services/prusa_mcp_server /app/prusa_mcp_server
COPY services/prusa_mcp_server/requirements-mcp.txt /app/

# Install Python dependencies (prusa-mcp installed via pip from GitHub)
RUN pip install --no-cache-dir -r requirements-mcp.txt

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Expose port
EXPOSE 8765

# Health check.
#
# A TCP connect rather than an HTTP GET: prusa-mcp v2 dropped httpx for httpx2,
# so the old `import httpx` check would fail on every probe. Requesting /sse is
# awkward anyway -- it is a stream, so a GET blocks until timeout -- and the
# SDK's DNS-rebinding protection answers 421 unless the Host header exactly
# matches an allowed entry. This mirrors the check in docker-compose.yml, which
# overrides this one when running under compose.
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import socket; s=socket.socket(); s.settimeout(5); s.connect(('127.0.0.1', 8765)); s.close()" || exit 1

# Run the server as a script (not as a module to avoid RuntimeWarning)
CMD ["python", "/app/prusa_mcp_server/run_server.py"]
