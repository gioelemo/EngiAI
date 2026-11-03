# Prusa MCP Server - External Deployment

This directory contains the externalized Prusa MCP server that can run as a standalone service, separate from your main chatbot application.

## Architecture

```
┌─────────────────────┐      HTTP/SSE      ┌──────────────────────┐
│   Main Chatbot      │ ◄─────────────────► │  Prusa MCP Server    │
│   (Agent Code)      │    Port 8765        │  (Standalone)        │
└─────────────────────┘                     └──────────────────────┘
         │                                            │
         │                                            │
         ▼                                            ▼
   LangGraph Agents                          Prusa Connect API
   (Engineering, HPC, etc.)                  (3D Printer Control)
```

## Files

- **`server.py`**: HTTP/SSE wrapper for the Prusa MCP server
- **`run_server.py`**: Script entry point that calls `server.main()`
- **`client.py`**: Backwards-compatible re-export of the MCP client, which now lives in `src/tools/mcp_client.py`
- **`requirements-mcp.txt`**: The server's dependencies, with `prusa-mcp` pinned to a commit
- **`Dockerfile`**: Docker image for the standalone server
- **`run.sh`**: Bash script to run the server locally
- **`README.md`**: This file

## Deployment Options

### Option 1: Run Locally (Development)

**1. Install dependencies:**
```bash
cd /path/to/engineer-assistant
pip install -r services/prusa_mcp_server/requirements-mcp.txt
```

**2. Start the MCP server:**
```bash
./services/prusa_mcp_server/run.sh
```

> **Port:** `run.sh` defaults to `8765` and exports it, so the banner it prints
> and the port the server binds always agree. Override with
> `PRUSA_MCP_PORT=… ./services/prusa_mcp_server/run.sh`.
>
> Note the script sources `services/.env`, **not** the repo-root `.env` — it
> `cd`s to its own parent directory first. Setting `PRUSA_MCP_PORT` in the
> top-level `.env` has no effect here.
>
> Starting the server any other way — `python -m prusa_mcp_server.server`,
> `python run_server.py`, or calling `main()` — bypasses those defaults:
> `main()` reads `PRUSA_MCP_PORT` from the environment and falls back to `8000`,
> the port MMORE occupies. Export the variable yourself on those paths. (The
> Docker image does exactly that via `ENV PRUSA_MCP_PORT=8765`.)

**3. In another terminal, start your chatbot:**
```bash
export SKIP_MCP=false
export PRUSA_MCP_URL=http://localhost:8765
streamlit run src/ui/streamlit_app.py
```

### Option 2: Docker Compose (Recommended for Production)

**1. Nothing to prepare:**
The image installs `prusa-mcp` from GitHub at build time (see `services/prusa_mcp_server/requirements-mcp.txt`); no local `prusa-mcp` checkout is needed.

**2. Start both services:**
```bash
make docker-up   # or: ./docker-compose-wrapper.sh up -d
# (the wrapper creates the MMORE bind-mount targets; a bare `docker compose up`
#  leaves Milvus Lite with a directory where it needs a file)
```

This will start:
- **Prusa MCP Server** on port 8765
- **Main Chatbot** on port 8501 (connected to MCP server)
- **MMORE RAG** on port 8000
- **Canvas MCP Server** on 127.0.0.1:8766
- **PostgreSQL** on port 5432

**3. View logs:**
```bash
# MCP Server logs
./docker-compose-wrapper.sh logs -f prusa-mcp-server

# Chatbot logs
./docker-compose-wrapper.sh logs -f chatbot
```

**4. Stop services:**
```bash
make docker-down   # or: ./docker-compose-wrapper.sh down
```

### Option 3: Separate Docker Containers (Advanced)

Deploy the MCP server and chatbot on different machines:

**On Server A (MCP Server):**
```bash
# Build the MCP server image
docker build -f services/prusa_mcp_server/Dockerfile -t prusa-mcp-server .

# Run the MCP server (tokens provisioned on the host via `make prusa-login`)
docker run -d \
  --name prusa-mcp-server \
  -p 8765:8765 \
  -e PRUSA_TOKEN_FILE=/app/data/prusa_tokens.json \
  -v $(pwd)/data:/app/data \
  prusa-mcp-server
```

`-p 8765:8765` publishes the port on every interface, which this setup needs, so
anything that can reach Server A can drive the printer: the server has no
authentication, and the print confirmation runs in the chatbot. Firewall the
port to Server B, and add Server A's hostname to `PRUSA_MCP_ALLOWED_HOSTS`.

**On Server B (Chatbot):**
```bash
# Set the MCP server URL to point to Server A.
# One LLM key for the cloud provider in use (OPENAI_API_KEY or GOOGLE_API_KEY);
# web search needs no key.
docker run -d \
  --name engiai \
  -p 8501:8501 \
  -e OPENAI_API_KEY=your-key \
  -e SKIP_MCP=false \
  -e PRUSA_MCP_URL=http://server-a-ip:8765 \
  engiai-chatbot
```

### Option 4: Kubernetes Deployment

**1. Create MCP Server Deployment:**
```yaml
# mcp-server-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: prusa-mcp-server
spec:
  replicas: 1
  selector:
    matchLabels:
      app: prusa-mcp-server
  template:
    metadata:
      labels:
        app: prusa-mcp-server
    spec:
      containers:
      - name: prusa-mcp-server
        image: your-registry/prusa-mcp-server:latest
        ports:
        - containerPort: 8765
        env:
        - name: PRUSA_TOKEN_FILE
          value: /app/data/prusa_tokens.json
        volumeMounts:
        - name: prusa-tokens
          mountPath: /app/data
      volumes:
      - name: prusa-tokens
        secret:
          secretName: prusa-tokens  # contains prusa_tokens.json created by `make prusa-login`
---
apiVersion: v1
kind: Service
metadata:
  name: prusa-mcp-server
spec:
  selector:
    app: prusa-mcp-server
  ports:
  - port: 8765
    targetPort: 8765
```

**2. Deploy:**
```bash
kubectl apply -f mcp-server-deployment.yaml
```

**3. Configure chatbot to use the service:**
```yaml
env:
- name: PRUSA_MCP_URL
  value: "http://prusa-mcp-server:8765"
- name: SKIP_MCP
  value: "false"
```

## Environment Variables

### MCP Server Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `PRUSA_MCP_HOST` | Host to bind the server to | `127.0.0.1` via `run.sh`; `0.0.0.0` inside the Docker image, published on `PRUSA_MCP_BIND` (default `127.0.0.1`) by compose |
| `PRUSA_MCP_PORT` | Port to run the server on. `run.sh` and the Docker image both default to `8765`; starting the server any other way falls back to `8000` | `8765` via `run.sh` / Docker, `8000` otherwise |
| `PRUSA_TOKEN_FILE` | OAuth2 token file (run `make prusa-login` on the host to populate) | `~/.config/prusa-mcp/tokens.json` |

### Chatbot Client Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `SKIP_MCP` | Skip MCP integration | `false` (but `.env.example` ships `SKIP_MCP=True`) |
| `PRUSA_MCP_URL` | URL of external MCP server | `http://localhost:8765` |

## Testing the Connection

**1. Check if MCP server is running:**
```bash
curl http://localhost:8765/sse
```

**2. Test from Python:**
```python
from prusa_mcp_server.client import MCPSSEClient
import asyncio


async def test():
    client = MCPSSEClient("http://localhost:8765")

    # List tools
    tools = await client.list_tools()
    print(f"Available tools: {[t.name for t in tools]}")


asyncio.run(test())
```

## Troubleshooting

### Server won't start

**Error**: `ModuleNotFoundError: No module named 'prusa_mcp'`

**Solution**: Ensure `prusa-mcp` is installed:
```bash
pip install -r services/prusa_mcp_server/requirements-mcp.txt
```

### Connection refused

**Error**: `Connection refused to http://localhost:8765`

**Solution**:
1. Check if server is running: `docker ps` or `ps aux | grep prusa`
2. Check firewall rules
3. Verify port is not in use: `lsof -i :8765`

### Docker: prusa-mcp fails to install

**Solution**: The image clones `prusa-mcp` from GitHub at build time (`services/prusa_mcp_server/requirements-mcp.txt`). Check network access to github.com and that the pinned commit still exists, then rebuild with `make docker-rebuild-prusa`.

### Chatbot can't connect to MCP server

**Solution**:
1. Ensure `SKIP_MCP=false` is set
2. Check `PRUSA_MCP_URL` points to correct host/port
3. Verify network connectivity between containers
4. Check MCP server logs for errors

## Security Considerations

1. **Authentication**: Consider adding API key authentication for production
2. **Network**: Use private networks in Docker/K8s
3. **TLS**: Enable HTTPS for production deployments
4. **Credentials**: Use secrets management for Prusa Connect credentials
5. **Firewall**: Restrict access to MCP server port (8765)

## Benefits of External Deployment

✅ **Scalability**: Run multiple chatbot instances with one MCP server
✅ **Isolation**: MCP server crashes don't affect chatbot
✅ **Updates**: Update MCP server without redeploying chatbot
✅ **Monitoring**: Separate logs and metrics for each service
✅ **Resource Management**: Allocate resources independently
✅ **Security**: Network isolation and firewall rules

## Migration from Embedded MCP

PrusaAgent always connects over SSE to `PRUSA_MCP_URL` (default `http://localhost:8765`); there is no embedded stdio mode any more.

```bash
# Set environment variables
export SKIP_MCP=false
export PRUSA_MCP_URL=http://localhost:8765

# Start external MCP server first
./services/prusa_mcp_server/run.sh

# Then start chatbot
streamlit run src/ui/streamlit_app.py
```
