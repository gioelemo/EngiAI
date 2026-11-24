# Docker Deployment Guide

This guide explains how to deploy the EngiAI chatbot using Docker on Windows Server or any other platform.

## Prerequisites

- Docker installed on your system
- Docker Compose (optional, but recommended)
- Credentials for the selected LLM provider, or a local Ollama model

### External Services

1. **MMORE RAG Service** - Multimodal document retrieval system
   - Runs from the official upstream image, pinned in `docker-compose.yml`,
     through a small local layer (`services/mmore/Dockerfile`) that carries
     three fixes it needs to start on a cold cache and process a PDF. Nothing to clone and no
     patches to apply: `./docker-compose-wrapper.sh up -d` pulls the base and builds it.
   - Default URL: `http://localhost:8000`; override with `MMORE_RAG_URL` in `.env`
   - Override the image with `MMORE_IMAGE`. See `services/mmore/README.md`
     before bumping the pin.
   - After the first start, build the index with `make mmore-index`.

2. **Prusa Connect MCP Server** (Optional - only if using 3D printer integration)
   - Installed as a pip dependency from git
     (`prusa-mcp @ git+https://github.com/gioelemo/prusa-mcp.git`), declared in
     `services/prusa_mcp_server/requirements-mcp.txt`
   - Built automatically into the `prusa-mcp-server` Docker image by
     `services/prusa_mcp_server/Dockerfile`
   - See `services/prusa_mcp_server/README.md` for configuration
   - Set `SKIP_MCP=false` to enable

These services run as separate containers/processes and the EngiAI connects to them via network.

## Quick Start

### Option 1: Using Docker Compose (Recommended)

1. **Create a `.env` file** from the example:
   ```bash
   cp .env.example .env
   ```

2. **Edit the `.env` file** and configure the LLM and search providers:
   ```bash
   OPENAI_API_KEY=your_actual_openai_key
   SEARCH_PROVIDER=duckduckgo
   ```

3. **Build and run with Docker Compose**:
   ```bash
   ./docker-compose-wrapper.sh up -d     # or: make docker-up
   ```
   Always go through the wrapper (or `make docker-up`, which calls it) rather
   than `docker compose` directly: the wrapper creates the `data/mmore/`
   bind-mount targets and touches the Milvus Lite database files, without which
   Docker substitutes a directory for the missing `data/mmore/index/mmore.db`
   and the MMORE service — a health-gated dependency of the chatbot — cannot
   start. (`make docker-up` also starts the host helper service on port 9999.)

4. **Access the application**:
   Open your browser and navigate to `http://localhost:8501`

5. **View logs**:
   ```bash
   ./docker-compose-wrapper.sh logs -f chatbot
   ```

6. **Stop the application**:
   ```bash
   ./docker-compose-wrapper.sh down
   ```

### Option 2: Using Docker CLI

1. **Build the Docker image**:
   ```bash
   docker build -t engiai-chatbot .
   ```

2. **Run the container** with environment variables:
   ```bash
   docker run -d \
     --name engiai \
     -p 8501:8501 \
     -e OPENAI_API_KEY=your_openai_key \
     -e SEARCH_PROVIDER=duckduckgo \
     -v $(pwd)/data:/app/data \
     engiai-chatbot
   ```

3. **Access the application**:
   Open your browser and navigate to `http://localhost:8501`

## Windows Server Deployment

### Method 1: Build on Windows Server

1. Install Docker Desktop for Windows or Docker Engine
2. Clone your repository or copy the project files to the server
3. Follow the "Quick Start" instructions above

### Method 2: Transfer Image from Another Machine

If you build the image on your local machine and want to deploy on Windows Server:

1. **On your build machine** (Mac/Linux):
   ```bash
   # Build the image
   docker build -t engiai-chatbot .

   # Save the image to a tar file
   docker save -o engiai-chatbot.tar engiai-chatbot
   ```

2. **Transfer the tar file** to Windows Server (via SCP, FTP, USB, etc.)

3. **On Windows Server**:
   ```powershell
   # Load the image
   docker load -i engiai-chatbot.tar

   # Create a .env file with your API keys
   # Then run with Docker Compose or Docker CLI
   docker run -d `
     --name engiai `
     -p 8501:8501 `
     --env-file .env `
     -v ${PWD}/data:/app/data `
     engiai-chatbot
   ```

### Method 3: Using a Container Registry

1. **Push to Docker Hub** (or another registry):
   ```bash
   # Tag the image
   docker tag engiai-chatbot your-username/engiai-chatbot:latest

   # Login to Docker Hub
   docker login

   # Push the image
   docker push your-username/engiai-chatbot:latest
   ```

2. **On Windows Server**, pull and run:
   ```powershell
   docker pull your-username/engiai-chatbot:latest

   docker run -d `
     --name engiai `
     -p 8501:8501 `
     --env-file .env `
     -v ${PWD}/data:/app/data `
     your-username/engiai-chatbot:latest
   ```

## Environment Variables

### Provider Variables
- `OPENAI_API_KEY` or `GOOGLE_API_KEY`: Credential for the selected remote LLM
- `SEARCH_PROVIDER`: `duckduckgo` by default; set to `tavily` only when desired
- `TAVILY_API_KEY`: Required only when `SEARCH_PROVIDER=tavily`

### Important Variables
- `SKIP_MCP`: Disable the Prusa and whiteboard-canvas MCP integrations (code default: `false`)
  - Outside Docker, set to `true` to disable both
  - Under docker-compose it has no effect: the chatbot service forces `SKIP_MCP=false` (see below)

### Optional Variables

- `LLM_MODEL`: Model to use (default: `openai:gpt-4.1`)
- `DATABASE_URL`: Database connection string. Leave it unset under Docker Compose,
  which builds `postgresql://engiai_user:${POSTGRES_PASSWORD}@postgres:5432/engineer_assistant`;
  outside Docker the default is `sqlite:///data/conversations.db`
- `LANGCHAIN_TRACING`: Enable LangSmith tracing (default: `false`)

See `.env.example` in the project root for all available configuration options.

### About MCP Server (Prusa 3D Printer Integration)

The application includes optional integration with Prusa Connect via an MCP (Model Context Protocol) server for 3D printer management. For most deployments it is not needed, but note that setting `SKIP_MCP=true` in `.env` does nothing under Docker Compose (see below).

**To enable Prusa integration** (advanced):
1. Run the one-time OAuth2 login on the host with `make prusa-login` (writes `./data/prusa_tokens.json`, which the container mounts as `PRUSA_TOKEN_FILE=/app/data/prusa_tokens.json`)
2. Set `SKIP_MCP=false` (docker-compose already forces this for the chatbot service)
3. Point `PRUSA_MCP_URL` at the server — docker-compose sets `http://prusa-mcp-server:8765` automatically; use `http://localhost:8765` when running the server outside Docker via `make run-mcp`

`SKIP_MCP` gates the whiteboard canvas as well as the printer, so disabling it turns off both — use `SKIP_CANVAS` to disable only the whiteboard.

In Docker the `.env` value is overridden: `docker-compose.yml` sets `SKIP_MCP=false` in the chatbot service's `environment:` block, and the chatbot additionally waits for `prusa-mcp-server` to become healthy. To run without the printer integration you must override both — e.g. a `docker-compose.override.yml` that sets `SKIP_MCP=true` on the chatbot and removes the `prusa-mcp-server` service together with its `depends_on` entry.

### About HPC Cluster Integration (SSH Access)

For a shared workstation, use the [managed HPC broker](usage/hpc.md) rather than
the direct SSH mechanism below. The broker keeps the technical account's private
key outside Docker under a dedicated macOS service identity and adds resource
limits plus audit logging.

For personal/development deployments, the Docker configuration mounts the host
directory selected by `SSH_HOST_DIR` (default: `~/.ssh`) into the container. This
enables:
- Connection to HPC clusters (like ETH's Euler cluster)
- SLURM job submission and monitoring
- Remote file operations

**How it works:**
1. Your `~/.ssh` directory is mounted read-only to `/root/.ssh-host` in the container
2. The `docker-entrypoint.sh` script copies the SSH configuration and sets proper permissions (600 for keys, 644 for known_hosts)
3. SSH client is pre-installed in the container

**What you need:**
- Your `~/.ssh/config` file with host aliases (e.g., "euler")
- SSH private keys in `~/.ssh/`
- The remote host's entry in `~/.ssh/known_hosts` (add it by connecting once from your host machine)

**For passphrase-protected SSH keys:**
If your SSH key is protected with a passphrase, you need to use SSH agent forwarding:

1. **Start SSH agent and add your key** (on your host machine):
   ```bash
   # Start the SSH agent
   eval "$(ssh-agent -s)"

   # Add your SSH key (you'll be prompted for the passphrase once)
   ssh-add ~/.ssh/id_rsa  # or id_ed25519, or whatever your key is named

   # Verify the key is loaded
   ssh-add -l
   ```

2. **Start the container** (the SSH agent socket is automatically mounted):
   ```bash
   ./docker-compose-wrapper.sh up -d
   ```

3. **The container will use your host's SSH agent** - no passphrase required!

**Alternative: Use an unencrypted key** (less secure):
If you prefer not to use SSH agent, you can create a separate SSH key without a passphrase specifically for the container:
```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_docker_euler -N ""
# Then add this key to your Euler account's authorized_keys
```

**Testing SSH connection:**
Once the container is running, you can test the SSH connection through the chatbot UI by asking it to connect to the HPC cluster.

**Security notes:**
- SSH keys are mounted read-only from your host
- Keys are copied into the container (not shared directly)
- Container is isolated from your host system
- For production, consider using SSH agent forwarding or secrets management

## Data Persistence

The application stores conversation data in the `/app/data` directory. To persist this data:

1. **Using Docker Compose**: The `docker-compose.yml` already mounts `./data:/app/data`

2. **Using Docker CLI**: Add the volume mount:
   ```bash
   -v $(pwd)/data:/app/data
   ```

## Troubleshooting

### Container won't start - Configuration Error

**Error**: `ValueError` in config validation

**Solution**: A `ValueError` at startup means a setting has an invalid *value*
(for example `LLM_TEMPERATURE`, `SEARCH_PROVIDER` or `LLM_MODEL_LABELS`); the
message names it. A missing key only logs a warning: you need one LLM key for
the cloud provider in use (`OPENAI_API_KEY` or `GOOGLE_API_KEY`), none for
`ollama:` models, and `TAVILY_API_KEY` only with `SEARCH_PROVIDER=tavily`.

### Port 8501 already in use

**Solution**: Either stop the service using port 8501 or map to a different port:
```bash
docker run -p 8080:8501 ...  # Access on http://localhost:8080
```

### Database connection issues

**Solution**: Under Docker Compose the chatbot uses the `postgres` service (leave `DATABASE_URL` unset); check that it is healthy with `./docker-compose-wrapper.sh ps`. With a custom PostgreSQL URL, ensure the database is accessible from the container. With SQLite (the default outside Docker), ensure the data directory is mounted.

### Viewing container logs

```bash
# Using Docker Compose
./docker-compose-wrapper.sh logs -f chatbot

# Using Docker CLI
docker logs -f engiai
```

### Restarting the container

```bash
# Using Docker Compose
./docker-compose-wrapper.sh up -d --force-recreate --no-deps chatbot   # not "restart": on macOS it breaks the SSH-agent socket mount

# Using Docker CLI
docker restart engiai
```

## Health Check

The application includes a health check endpoint. You can verify the application is running:

```bash
curl http://localhost:8501/_stcore/health
```

## Updating the Application

1. **Pull latest code** from your repository
2. **Rebuild and restart everything**:
   ```bash
   make docker-rebuild
   ```

To rebuild a single service instead of the whole stack, leaving the others
running:

```bash
make docker-rebuild-chatbot   # just the Streamlit app
make docker-rebuild-prusa     # just the Prusa MCP server
make mmore-rebuild            # the derived MMORE image, re-pulling its base
```

## Security Best Practices

1. **Never commit `.env` files** with real API keys to version control
2. **Use secrets management** in production (Docker secrets, Kubernetes secrets, etc.)
3. **Restrict network access** to the container if needed
4. **Regularly update** the base image and dependencies

## Production Considerations

### Using Docker Swarm or Kubernetes

For production deployments, consider:
- Using orchestration platforms (Docker Swarm, Kubernetes)
- Implementing load balancing
- Setting up automated backups for the data directory
- Using managed databases instead of SQLite
- Implementing monitoring and alerting

### Resource Limits

Add resource limits to prevent excessive resource usage:

```yaml
# In docker-compose.yml
services:
  chatbot:
    # ... other configuration ...
    deploy:
      resources:
        limits:
          cpus: '2'
          memory: 4G
        reservations:
          cpus: '1'
          memory: 2G
```

## MMORE RAG Evaluation Service

For running agent evaluations with MMORE RAG enabled, a separate Docker Compose file is provided that runs on a different port to avoid conflicts with the main application.

### Why a Separate Service?

- **Port isolation**: Eval service runs on port 8001, main service on port 8000
- **Independent volumes**: Separate cache and upload volumes prevent data conflicts
- **Parallel execution**: Run evaluations while the main application is running

### Starting the Evaluation Service

```bash
# Start MMORE for evaluations (port 8001)
make mmore-eval-up

# Check status
make mmore-eval-status

# View logs
make mmore-eval-logs

# Stop when done
make mmore-eval-down
```

### Running Evaluations with MMORE

```bash
# Use the dedicated make command
make mmore-eval-run ARGS="--problem beams2d --samples 5 --scorers all --seed 1"

# Or set the environment variable manually
MMORE_RAG_URL=http://localhost:8001 python benchmarks/evaluations/evaluate_agent.py \
  --problem beams2d --samples 5 --mmore
```

### Service Comparison

| Service | Started by | Container | Host Port | Index |
|---------|-----------|-----------|-----------|-------|
| Main MMORE | `make docker-up` | `mmore-rag-service` | 8000 | `data/mmore/index/` |
| Eval MMORE | `make mmore-eval-up` | `mmore-rag-eval` | 8001 | `data/mmore/index-eval/` |

Both are defined in `docker-compose.yml` from a shared YAML anchor, so they
always run the same pinned image and config. The eval service sits behind the
`eval` profile and starts under its own compose project
(`engiai-mmore-eval`), which means `make docker-down` cannot terminate a
running evaluation. They have separate index directories — earlier versions
bind-mounted a single Milvus Lite file into both containers with unguarded
concurrent writes.

They share the model cache at `data/mmore/cache/`. Start the main service
first and let it warm the cache, rather than having both race the same
multi-gigabyte download.

See `benchmarks/evaluations/README.md` for detailed evaluation documentation.

## Support

For issues and questions:
- Check the main README.md in the project root
- Review the [Database Setup Guide](database_setup.md) for database configuration
- Check Docker logs for error messages
