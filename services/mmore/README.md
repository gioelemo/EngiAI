# MMORE RAG service

EngiAI runs [MMORE](https://github.com/EPFLiGHT/mmore) from the official
upstream container image, through a thin derived image built locally over a
pinned digest. There is no repository to clone and no patches to apply by
hand: `make docker-up` pulls the pinned base, builds the derived layer and
starts the service.

> **We do not run the upstream image directly.** `services/mmore/Dockerfile`
> adds four fixes to the pin below, without which `mmore live-retrieval`
> either cannot start or cannot process a PDF. Each is documented with its
> crash and its evidence in that file, along with the condition for deleting
> it. Everything else comes from upstream unchanged.
>
> The derived layer is four `RUN` lines and takes a few seconds. The slow part
> of a first start is the base image (~1.4 GB) and the models it downloads at
> run time, not the build.

| | |
|---|---|
| **Base image (pinned)** | `ghcr.io/epflight/mmore:sha-0048cc6-cpu` |
| **Digest** | `sha256:68c3361c8f4deb8d9aa3d3904c261b35e2dae10361245b45bd40650589bc2ce1` |
| **Upstream** | `EPFLiGHT/mmore` @ `0048cc6` — release tag `v2`, version 2.0.0, 2026-07-24 |
| **Architectures** | `linux/amd64`, `linux/arm64` (native on Apple Silicon) |
| **Override** | `MMORE_IMAGE` in `.env` |

## Never use the `edge-*` tags

`edge-cpu` and `edge-gpu` move on **every** upstream push to `main`. They
currently resolve to the same digest as `sha-0048cc6-cpu`, but that will stop
being true the next time upstream merges anything. Pin a `sha-*` tag.

Upstream publishes no `latest` and no semantic-version tags — `sha-<commit>-cpu`
and `sha-<commit>-gpu` are the only stable identifiers available.

## Bumping the pin

```bash
# 1. find the current commit tag and digest
docker buildx imagetools inspect ghcr.io/epflight/mmore:edge-cpu

# 2. confirm the sha-* tag you intend to pin is multi-arch. Check BOTH
#    variants: -cpu and -gpu are pinned separately and must move together.
docker buildx imagetools inspect ghcr.io/epflight/mmore:sha-<new>-cpu
docker buildx imagetools inspect ghcr.io/epflight/mmore:sha-<new>-gpu

# 3. edit the sha in FOUR places, plus the table above
#      docker-compose.yml          MMORE_BASE_IMAGE default   (-cpu)
#      docker-compose.gpu.yml      MMORE_BASE_IMAGE default   (-gpu)
#      .env.example                MMORE_IMAGE                (-cpu)
#      .env.example                MMORE_IMAGE_GPU            (-gpu)
pytest tests/test_scripts/test_mmore_pin_consistency.py   # asserts all four agree

# 4. rebuild the derived image against the new base, restart, and gate the
#    bump on the live contract test
make mmore-rebuild
make test-mmore-live

# 5. if the evaluation service is in use, rebuild it too
make mmore-eval-rebuild
```

Step 3 has four edit points because the CPU and GPU bases are pinned
independently. Miss one and the two paths run different upstream builds: the
GPU service would stay on the old sha while the CPU service moves, and nothing
at run time reports the divergence. `test_mmore_pin_consistency.py` fails on
exactly that, so run it rather than eyeballing the four lines.

Step 5 is easy to forget. Both services share the `engiai-mmore:local` image
but run under separate compose projects, so `make mmore-rebuild` leaves the
eval container on the previous build — the two would quietly run different
code until the eval service is recreated.

Note step 4 **rebuilds** rather than pulls. `docker compose pull` is a no-op
for this service — it runs `engiai-mmore:local` with `pull_policy: never`, so
pull just reports `Skipped`. The upstream pin reaches the image through the
`MMORE_BASE_IMAGE` build arg, so it only takes effect on a rebuild.

Step 4 is the important one. The rest of the test suite is fully mocked and
would not notice an upstream API change — that is exactly how the v1→v2 switch
from a synchronous `201` to an asynchronous `202` could have slipped through.

Also re-check the four fixes in `Dockerfile` after a bump: the `sed` for
`preload=False` fails the build loudly if upstream changes that line, but the
CA-certificate install, the `transformers` pin and the NLTK download will
silently keep applying even if they are no longer needed. The condition for
deleting each is recorded there.

## Files here

| File | Purpose |
|---|---|
| `retriever_config.yaml` | Mounted read-only at `/config/retriever_config.yaml`. Collection name, hybrid weight, `k`, database path. |
| `index_manifest.yaml` | Which documents belong in the index, and under which `file_id`. Drives `make mmore-index`. |
| `frozen-v1/` | The pre-migration stack, archived for paper reproducibility. Not runnable as-is — see its README. |

## Container facts worth knowing

The image's `ENTRYPOINT` is `["/bin/bash"]` with no `CMD`, so anything passed
as a compose `command:` arrives as *bash arguments*. `docker-compose.yml`
therefore overrides `entrypoint: ["mmore"]`. The `mmore` console script is on
`PATH` (the image prepends `/app/.venv/bin`), so no venv activation is needed.

Three mounts are off-limits:

- **Never mount over `/app` or `/app/src`.** MMORE is installed *editable*
  against `/app/src`; overlaying it makes the package disappear.
- **Never mount over `/home/mmoreuser` wholesale.** The venv interpreter
  symlinks into `/home/mmoreuser/.local/share/uv/python/`. Mount
  `/home/mmoreuser/.cache` only.
- Uploads must land at `/app/uploads` — MMORE's `UPLOAD_DIR` is `./uploads`,
  relative to `WORKDIR=/app`.

The container runs as `mmoreuser` (uid 1000, gid 1000). On Docker Desktop the
bind mounts under `data/mmore/` are writable as-is. On a Linux host whose user
is not uid 1000, add a `docker-compose.override.yml`:

```yaml
services:
  mmore-rag-service:
    user: "${UID}:${GID}"
```

## Endpoints

`mmore live-retrieval` mounts the index and retriever routers on one app:

| Method | Path | Notes |
|---|---|---|
| `GET` | `/` | Health check. **There is no `/health`** — that belongs to the separate `mmore rag` server, which we do not run. |
| `POST` | `/v1/files` | Upload. Returns **202** + `{jobId, fileId}`; indexing runs on a background queue. `409` if the id exists. |
| `PUT` | `/v1/files/{fileId}` | Replace in place. Also 202 + `jobId`. |
| `DELETE` | `/v1/files/{fileId}` | Remove the file and its vectors. |
| `GET` | `/v1/jobs/{jobId}` | Job snapshot. `status` is one of `queued`, `processing`, `done`, `failed`. |
| `GET` | `/v1/jobs/{jobId}/events` | Server-sent events, one frame per status change. |
| `POST` | `/v1/retrieve` | `{query, fileIds, maxMatches, minSimilarity}` → ranked chunks. |
| `GET` | `/v1/chunks/{fileId}/{chunkId}` | Fetch one chunk, for resolving citations. |
| `GET` | `/list_files?collection_name=…` | List indexed file ids. |

Job records live in memory and are evicted after two hours, and are lost on
restart. The durable answer to "is this document indexed?" is `/list_files`,
not the job.

## First start is slow

A cold cache downloads roughly 1.5 GB of models (MiniLM-L6-v2, SPLADE and the
bge reranker). The healthcheck allows 600s of `start_period` for this, and the
chatbot container waits on the service being healthy. The cache is bind-mounted
to `data/mmore/cache/` and shared with the evaluation service, so the cost is
paid once — start the main service first and let it warm the cache before
bringing up the eval service, rather than having both race the same download.
