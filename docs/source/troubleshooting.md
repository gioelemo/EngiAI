# Troubleshooting Guide

This guide helps you diagnose and fix common issues with EngiAI.

## Docker Issues

### Container Won't Start

**Symptoms**: Container exits immediately or fails health checks

**Check logs**:
```bash
docker-compose logs -f chatbot
```

**Common Causes**:

1. **Missing API keys**:
   ```bash
   # Check your .env file
   cat .env | grep API_KEY
   ```
   Solution: Set one LLM key for the cloud provider in use (`OPENAI_API_KEY` or
   `GOOGLE_API_KEY`); none is needed for `ollama:` models, and `TAVILY_API_KEY`
   only with `SEARCH_PROVIDER=tavily`

2. **Port already in use**:
   ```bash
   # Check what's using port 8501
   lsof -i :8501
   ```
   Solution: Stop the conflicting service or change port in `docker-compose.yml`

3. **Insufficient resources**:
   - Increase Docker memory allocation (Docker Desktop → Settings → Resources)
   - Recommended: 4GB RAM minimum

### Can't Access UI

**Symptom**: Browser can't connect to http://localhost:8501

**Steps**:
1. Check containers are running:
   ```bash
   docker-compose ps
   ```
   All containers should show "Up" status

2. Check Docker Desktop is running (if using Docker Desktop)

3. Try accessing via Docker host IP:
   ```bash
   # Find container IP
   docker inspect engiai-chatbot | grep IPAddress
   ```

4. Check firewall settings (Linux):
   ```bash
   sudo ufw allow 8501
   ```

### Permission Errors (Linux)

**Symptom**: "Permission denied" errors

**Solution**: Add user to docker group:
```bash
sudo usermod -aG docker $USER
# Log out and back in for changes to take effect
```

### Out of Disk Space

**Symptom**: Build fails or containers crash

**Check disk usage**:
```bash
docker system df
```

**Clean up**:
```bash
# Remove unused images and containers
docker system prune -a

# Remove specific images
docker rmi $(docker images -q)
```

## Local Development Issues

### Ruff Not Found in VS Code

**Symptom**: VS Code shows "Ruff not found"

**Solutions**:
1. Ensure conda environment is activated:
   ```bash
   conda activate engiai
   ```

2. Restart VS Code after activating environment

3. Set Python interpreter in VS Code:
   - `Cmd/Ctrl + Shift + P` → "Python: Select Interpreter"
   - Choose `engiai` conda environment

### Pre-commit Not Working

**Symptom**: Hooks don't run on commit

**Solutions**:
1. Reinstall hooks:
   ```bash
   pre-commit install
   ```

2. Run manually to test:
   ```bash
   pre-commit run --all-files
   ```

3. Skip hooks temporarily (not recommended):
   ```bash
   git commit --no-verify
   ```

### Environment Creation Fails

**Symptom**: `conda env create` fails

**Solutions**:
1. Update conda:
   ```bash
   conda update -n base conda
   ```

2. Clear conda cache:
   ```bash
   conda clean --all
   ```

3. Try creating environment again:
   ```bash
   conda env remove -n engiai
   conda create -n engiai python=3.13 -y
   conda activate engiai
   make install
   ```

### Import Errors

**Symptom**: `ModuleNotFoundError` when running Python

**Solutions**:
1. Verify environment is activated:
   ```bash
   conda activate engiai
   which python  # Should point to conda env
   ```

2. Verify you're in project root:
   ```bash
   pwd  # Should show .../engiai
   ```

3. Reinstall package:
   ```bash
   pip install -e .
   ```

### Streamlit Command Not Found

**Symptom**: `streamlit: command not found`

**Solution**: Activate conda environment:
```bash
conda activate engiai
streamlit run src/ui/streamlit_app.py
```

## API & Configuration Issues

### Missing API Keys Error

**Symptom**: the logs show `Neither OPENAI_API_KEY nor GOOGLE_API_KEY is set`
and answers fail. A missing key only warns; a `ValueError` at startup is a
different problem (see [ValueError at startup](#valueerror-at-startup)).

**Check .env file exists**:
```bash
ls -la .env
```

**If missing**, create from example:
```bash
cp .env.example .env
# Edit .env and add your keys
```

**Verify keys are set**:
```bash
# Don't run this in production - just for debugging
cat .env | grep API_KEY
```

### Chatbot Not Responding

**Symptoms**: No response or timeout errors

**Possible Causes**:

1. **Invalid OpenAI API key**:
   - Verify key at https://platform.openai.com/api-keys
   - Check you have sufficient credits

2. **API rate limiting**:
   - Wait a few minutes and try again
   - Check OpenAI dashboard for rate limits

3. **Network issues**:
   ```bash
   # Test connectivity
   curl https://api.openai.com/v1/models -H "Authorization: Bearer $OPENAI_API_KEY"
   ```

### Web Search Not Working

**Symptom**: Search tool fails

**Check the selected search provider**:
- The default `SEARCH_PROVIDER=duckduckgo` requires internet access but no key.
- EngiAI uses DuckDuckGo Lite first. If DuckDuckGo temporarily blocks automated
  requests, it retries once and then uses keyless search-engine fallbacks. No
  Tavily credits are consumed in this mode.
- For Tavily, verify `SEARCH_PROVIDER=tavily` and `TAVILY_API_KEY` in `.env`.

### Database Errors

**Symptom**: "database is locked" or connection errors

**For SQLite**:
```bash
# Close other applications using the database
# Or use PostgreSQL instead
```

**For PostgreSQL**:
1. Check PostgreSQL is running:
   ```bash
   # Docker
   docker-compose ps postgres

   # Local (macOS)
   brew services list | grep postgresql

   # Local (Linux)
   sudo systemctl status postgresql
   ```

2. Verify connection string:
   ```bash
   # Check DATABASE_URL in .env
   cat .env | grep DATABASE_URL
   ```

3. For Docker, ensure hostname is `postgres` not `localhost`:
   ```bash
   # Correct for Docker
   DATABASE_URL=postgresql://user:pass@postgres:5432/engineer_assistant

   # Correct for local
   DATABASE_URL=sqlite:///data/conversations.db
   ```

### "Could not translate host name 'postgres'" (Local)

**Symptom**: Error when running locally with Streamlit

**Cause**: Your `.env` is configured for Docker

**Solution**: Change `DATABASE_URL` to use SQLite:
```bash
# In .env file
DATABASE_URL=sqlite:///data/conversations.db
```

### The whole stack fails to start after a Postgres major bump

**Symptom**: `make docker-up` never finishes. `docker compose logs postgres`
repeats:

```
FATAL:  database files are incompatible with server
DETAIL: The data directory was initialized by PostgreSQL version 15,
        which is not compatible with this version 17.
```

**Cause**: a major version cannot read another major's data directory. Postgres
exits, `restart: unless-stopped` restarts it into the same failure, and because
`chatbot` waits on `condition: service_healthy` nothing else comes up either —
so the visible symptom is the *whole stack* hanging, not a database error.

**Solution**: see [Upgrading the PostgreSQL major
version](database_setup.md#upgrading-the-postgresql-major-version). Short form,
if the conversation history is expendable:

```bash
./docker-compose-wrapper.sh down
docker volume rm engiai_postgres_data
./docker-compose-wrapper.sh up -d
```

### The app says "Could not open the database"

**Symptom**: every page shows only an error like:

```
Could not open the database at postgresql://engiai_user:***@postgres:5432/engineer_assistant:
(psycopg.OperationalError) ... FATAL: password authentication failed for user "engiai_user"
```

Older versions showed no error here: they switched to an empty SQLite
database, so the chat list looked empty instead.

**Cause**: `POSTGRES_PASSWORD` and the password inside `DATABASE_URL` disagree.
The first is what `initdb` gave the role **when the volume was created**; the
second is what the app connects with. They can diverge for months without
symptoms — the running database still has the old password — and the mismatch
only appears once the volume is recreated.

Nothing is lost: the conversations are still in the Postgres volume.

**Solution**: make them match in `.env`, then recreate the volume so `initdb`
applies the intended password:

```bash
grep -E '^(POSTGRES_PASSWORD|DATABASE_URL)=' .env    # compare the two
```

## MMORE / RAG Issues

### MMORE takes forever to become healthy on first start

**Expected.** A cold start pulls ~1.5 GB of image plus the embedding, SPLADE
and reranker weights. The healthcheck allows 600s for this, and the chatbot
waits on the service being healthy, so the whole stack appears to hang.

```bash
docker compose logs -f mmore-rag-service   # watch the model downloads
```

The cache lives in `data/mmore/cache/` and is shared with the evaluation
service, so this cost is paid once. Start the main service and let it warm the
cache *before* bringing up the eval service, rather than having both race the
same download.

### Search returns nothing, but the service is healthy

The service starts fine with an empty index — health says nothing about
content. Check what is actually indexed:

```bash
curl -s "http://localhost:8000/list_files?collectionName=my_docs"
make mmore-index-verify
```

If it is empty, build it: `make mmore-index` (or `make mmore-index-eval` for
port 8001).

If documents *are* indexed but results still come back empty, the score
threshold may be wrong for your MMORE version. The `search_documents` tool
filters at `MMORE_MIN_SIMILARITY` (default `0.3`); if an upstream bump changed
the score scale, that floor can silently suppress everything. Compare raw
scores with no floor:

```bash
python scripts/inspect_mmore.py --retrieve "topology optimization" --max-matches 10
```

### `409 Conflict` when adding a document

MMORE already holds that `fileId`. Upload does not overwrite. Either delete
first, or replace in place:

```bash
curl -X DELETE http://localhost:8000/v1/files/<fileId>
# or, for a manifest document:
python scripts/build_mmore_index.py --only <file_id> --force
```

`scripts/import_local_papers.py` treats a 409 as "already imported" and moves
on rather than retrying.

### An upload seems to hang

MMORE v2 indexes asynchronously, and `upload_file` blocks until the background
job finishes — that is deliberate, so callers can assume "returned means
searchable". Large scanned PDFs on CPU genuinely take minutes. Inspect the job:

```bash
curl -s http://localhost:8000/v1/jobs/<jobId>   # queued | processing | done | failed
```

Raise `MMORE_INDEX_TIMEOUT` (default 900s) if legitimate work is being cut off.
Note job records live in memory, expire after two hours, and are lost on
restart — the durable answer to "is it indexed?" is `/list_files`.

### Upload dies with "Connection reset by peer"

Almost always the container being OOM-killed mid-job (`docker inspect
mmore-rag-service --format '{{.State.ExitCode}}'` returns `137`). Processing a
PDF loads marker's six models plus the embedding and reranker models, which
peaks at several GB on top of whatever is already resident.

Two things make this much worse:

- **Both services indexing at once.** The main and eval services each need the
  full pipeline in memory. Build one index at a time.
- **Models stay resident after a job.** A service that has processed a PDF
  holds those models. `docker restart mmore-rag-service` releases them.

The reliable sequence on a memory-constrained host is:

```bash
docker restart mmore-rag-service   # drop retained models
make mmore-index
docker restart mmore-rag-service
make mmore-eval-up && make mmore-index-eval
```

If it still will not fit, raise Docker Desktop's memory limit
(Settings → Resources) or index on a larger machine and copy
`data/mmore/index/mmore.db` across — it is a single portable file.

### Permission denied writing the index (Linux)

The container runs as uid 1000. If your host user differs, the bind mounts
under `data/mmore/` are not writable. Add a `docker-compose.override.yml`:

```yaml
services:
  mmore-rag-service:
    user: "${UID}:${GID}"
```

Docker Desktop on macOS and Windows does not have this problem.

### `MMORE_PATH` no longer does anything

It pointed at a local MMORE source checkout that the stack no longer needs.
Remove it from your `.env`. MMORE now runs from a pinned upstream image; see
`services/mmore/README.md`.

## Prusa MCP Issues

### MCP Connection Failed

**Symptom**: Prusa agent can't connect

**Check MCP server is running**:
```bash
# For Docker deployment
docker-compose ps prusa-mcp-server

# Test connection
curl http://localhost:8765/sse
```

**Solutions**:
1. Check `SKIP_MCP` setting in `.env`:
   ```bash
   SKIP_MCP=true   # Disables MCP integration
   SKIP_MCP=false  # Enables MCP integration
   ```

2. Verify MCP server is accessible:
   ```bash
   # From container
   docker exec engiai-chatbot curl -v http://prusa-mcp-server:8765/sse
   ```

### Tools Not Loading

**Symptom**: Prusa-related tools missing

**Solution**: Tools load once at startup, so start the Prusa MCP server and then recreate the chatbot (see the next section). Outside Docker, `SKIP_MCP=true` turns the integration off if you don't need 3D printing; under Docker Compose it has no effect, because the chatbot service forces `SKIP_MCP=false`.

### The assistant says printer control is unavailable

**Symptom**: a printer question is answered with "3D printer control is not
available in this context — the Prusa MCP server is either switched off or was
unreachable at startup. Everything else still works."

**Cause**: the agent loaded no tools, either because `SKIP_MCP=true` or because
the server was down when the app started. Tools are loaded once at startup, so
starting the server afterwards is not enough — restart the app too.

```bash
docker compose up -d prusa-mcp-server
./docker-compose-wrapper.sh up -d --force-recreate --no-deps chatbot   # not "restart": on macOS it breaks the SSH-agent socket mount
```

This message is deliberate. Before it existed the same situation produced a
**blank reply**: with no tools bound, the model's whole response is a tool call,
which the agent strips rather than let it reach a tool that isn't there.

## Whiteboard Canvas Issues

Fuller coverage lives in [Whiteboard Canvas](usage/canvas.md); this is the
subset that gets mistaken for a broken app.

### The assistant says it cannot draw

**Symptom**: asked for a diagram, the assistant replies that the whiteboard is
unavailable.

**Cause**: the canvas MCP server is not reachable, so the agent is dropped
rather than offered — deliberately, so it can never claim to have drawn
something it could not.

```bash
docker compose ps excalidraw-mcp-server
docker logs excalidraw-mcp-server 2>&1 | grep "allowed hosts"
```

Check `SKIP_MCP` and `SKIP_CANVAS` are **both** `false`. `SKIP_MCP=true`
disables the canvas as well as the printer.

### Printer tools missing after enabling the canvas

**Symptom**: the app starts, but its startup log shows `Prusa MCP server
unreachable at <url>; the printer agent will have no tools`.

**Cause**: enabling the canvas means `SKIP_MCP=false`, which enables the Prusa
agent too. Without its server the app still starts, but printer questions get
the "not available" reply above. Start both servers, then recreate the chatbot,
since tools load once at startup:

```bash
docker compose up -d prusa-mcp-server excalidraw-mcp-server
```

### My drawing disappeared when the assistant drew

**Cause**: it was never sent. The UI only learns what is on the canvas when you
press **📤 Send to Chat**, so an unsent drawing is replaced by whatever the
assistant draws next. Send first.

### Drawings vanish between sessions

Scenes are stored per conversation in the EngiAI database and restored when you
reopen the chat. If they are not coming back, the conversation may never have
been saved — a chat with no messages is not written to the database, and its
whiteboard goes with it.

## Host Service & GUI Integration

### "Cannot connect to host service" Error

**Symptom**: Can't open PrusaSlicer or other GUI apps from Docker

**Check host service is running**:
```bash
lsof -i :9999
```

**Start host service** (on your local machine):
```bash
python services/host_service.py
```

**Verify from Docker**:
```bash
docker exec engiai-chatbot curl http://host.docker.internal:9999/health
```

### PrusaSlicer Won't Open

**Solutions**:
1. Verify PrusaSlicer is installed on host machine

2. Verify host service whitelist includes the app (in `services/host_service.py`)

### Port 9999 Already in Use

**Solution**: Change port in `.env`:
```bash
HOST_SERVICE_PORT=9998
```

Then restart both host service and Docker containers.

## SSH & HPC Connection Issues

### "SSH key is encrypted" Error (Docker)

**Symptom**: Can't connect to HPC cluster from Docker

**Solution**: Use SSH agent forwarding

1. **On host machine**, add key to SSH agent:
   ```bash
   # macOS
   ssh-add --apple-use-keychain ~/.ssh/id_ed25519

   # Linux
   ssh-add ~/.ssh/id_ed25519
   ```

2. **Verify key is loaded**:
   ```bash
   ssh-add -l
   ```

3. **Recreate the chatbot container**:
   ```bash
   ./docker-compose-wrapper.sh up -d --force-recreate --no-deps chatbot   # not "restart": on macOS it breaks the SSH-agent socket mount
   ```

### "Agent has no identities" Error

**Check SSH agent is running**:
```bash
echo $SSH_AUTH_SOCK
# Should show a path like: /private/tmp/com.apple.launchd.*/Listeners
```

**Start SSH agent if needed**:
```bash
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519
```

### Connection Works Locally But Fails in Docker

**Checklist**:
1. ✅ SSH agent is running on host: `ssh-add -l`
2. ✅ `SSH_AUTH_SOCK` environment variable is set
3. ✅ `~/.ssh/config` has `AddKeysToAgent yes` and `UseKeychain yes`
4. ✅ Recreate the chatbot container after adding keys (`up -d --force-recreate --no-deps chatbot`, not `restart`)

### SSH Key Permission Errors

**Fix permissions**:
```bash
chmod 700 ~/.ssh
chmod 600 ~/.ssh/id_ed25519
chmod 644 ~/.ssh/id_ed25519.pub
chmod 600 ~/.ssh/config
chmod 644 ~/.ssh/known_hosts
```

### HPC Job Submission Fails

**Common Issues**:

1. **Can't connect to cluster**:
   ```bash
   # Test SSH manually
   ssh your-cluster-alias
   ```

2. **SLURM commands not found**:
   - Verify you're on a login node
   - Check cluster documentation

3. **Job fails immediately**:
   ```bash
   # Check job logs
   cat slurm-<jobid>.out
   cat slurm-<jobid>.err
   ```

4. **Module not found**:
   ```bash
   # Check available modules
   module avail
   ```

## Performance Issues

### Slow Response Times

**Possible Causes**:

1. **Large document collection**:
   - Monitor MMORE service performance
   - Consider limiting search scope with file_ids

2. **Slow API responses**:
   - Check OpenAI API status
   - Try different model (e.g., gpt-4o-mini)

3. **Insufficient resources**:
   - Increase Docker memory allocation
   - Close other applications

### High Memory Usage

**Solutions**:
1. Limit conversation history length
2. Clear browser cache
3. Recreate the Docker containers:
   ```bash
   ./docker-compose-wrapper.sh up -d --force-recreate   # not "restart": on macOS it breaks the chatbot's SSH-agent socket mount
   ```

### Streamlit Performance Issues

**Solutions**:
1. Limit chat history length
2. Pick a smaller, faster model in the sidebar model picker (`LLM_MODEL_OPTIONS`)
3. Close unused browser tabs

**Clear Streamlit cache**:
```bash
streamlit cache clear
```

## Testing Issues

### Tests Failing

**Run tests with verbose output**:
```bash
pytest -v
```

**Run specific test**:
```bash
pytest tests/test_specific_file.py -v
```

**Skip slow tests**:
```bash
pytest -m "not slow"
```

### Import Errors in Tests

**Ensure package is installed**:
```bash
pip install -e .
```

## Common Error Messages

### "ModuleNotFoundError: No module named 'src'"

**Solution**: Install package in development mode:
```bash
pip install -e .
```

### ValueError at startup

**Solution**: A setting in `.env` has an invalid *value* (for example
`LLM_TEMPERATURE`, `SEARCH_PROVIDER` or `LLM_MODEL_LABELS`); the message names
it. Missing API keys never raise: you need one LLM key for the cloud provider
in use (`OPENAI_API_KEY` or `GOOGLE_API_KEY`), none for `ollama:` models, and
`TAVILY_API_KEY` only with `SEARCH_PROVIDER=tavily`.

### "Connection refused" (Port 8501)

**Solutions**:
1. Check Docker containers are running
2. Check firewall settings
3. Try different port in docker-compose.yml

### "OSError: [Errno 28] No space left on device"

**Solution**: Free up disk space or clean Docker:
```bash
docker system prune -a
```

## Getting Help

If your issue isn't covered here:

1. **Check logs**:
   ```bash
   # Docker
   docker compose logs -f chatbot

   # Local: the app logs to the terminal running Streamlit — there is no
   # application log file. (`data/local_import.log` is written only by
   # scripts/import_local_papers.py.)
   ```

2. **Search GitHub Issues**: https://github.com/gioelemo/EngiAI/issues

3. **Open a new issue** with:
   - Operating system
   - Python version
   - Full error message
   - Steps to reproduce
   - What you've tried

4. **Review documentation**:
   - [Installation Guide](installation.md)
   - [Configuration Guide](configuration.md)
   - [Docker Deployment](docker_deployment.md)

## Prevention Tips

1. ✅ Always activate conda environment before running commands
2. ✅ Keep `.env` file up to date with required keys
3. ✅ Use Docker for consistent deployment
4. ✅ Regularly update dependencies
5. ✅ Back up your database regularly
6. ✅ Monitor API usage and credits
7. ✅ Test in development before deploying to production
