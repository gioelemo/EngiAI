# Frozen MMORE v1 stack

This directory preserves the exact MMORE deployment that produced the RAG-axis
results reported in the EngiAI papers. It is an **archive**, not a working
configuration — nothing here is started by `make docker-up`.

Going-forward work runs the official upstream v2 image; see
[`../README.md`](../README.md).

## Why this exists

MMORE was never vendored into this repository. It lived as a manual clone of
`swiss-ai/mmore` outside the repo, carrying one local commit, two *uncommitted*
working-tree edits, and a `pip install "setuptools<72"` hotfix embedded in the
Docker Compose command. None of that was under version control, so the stack
that produced the published numbers was not reproducible by anyone — including
us, after a `git pull`.

Upstream has since renamed to `EPFLiGHT/mmore`, released v2.0.0, and changed
the ingest API from synchronous `201` to asynchronous `202 + jobId`. Migrating
is the right call, but it makes the published configuration unreachable. This
directory captures it first.

## What is here

| File | What it is |
|---|---|
| `MANIFEST.txt` | **Read this first.** Commits, checksums, index contents, retrieval hyperparameters. |
| `0001-cuda-device-autodetect.patch` | The one local commit (`fa24033`), not present on any upstream branch. |
| `0002-worktree-milvus-lite-and-splade-scipy.patch` | The two uncommitted working-tree edits. |
| `retriever_config.yaml` | The config mounted into the running container. |
| `index_config.yaml` | The config used to build the index. |
| `docker-compose.mmore-v1.yml` | The two service definitions, verbatim, as they stood before migration. |

The Milvus Lite database itself is **not** committed — it exceeds the 500 kB
`check-added-large-files` pre-commit limit and is a derived chunk store of
third-party PDFs. It is archived outside the repo; the path and sha256 are in
`MANIFEST.txt`.

## Reconstructing the stack

```bash
git clone https://github.com/EPFLiGHT/mmore.git mmore-v1   # formerly swiss-ai/mmore
cd mmore-v1
git checkout 6cd51f4
git am    < /path/to/frozen-v1/0001-cuda-device-autodetect.patch
git apply < /path/to/frozen-v1/0002-worktree-milvus-lite-and-splade-scipy.patch

# restore the index next to the source tree
tar xzf ~/Desktop/engiai-archive/mmore-v1-proc_demo.db.tar.gz
shasum -a 256 proc_demo.db   # must match MANIFEST.txt

# then, from the engineer-assistant repo root
MMORE_PATH=$PWD/../mmore-v1 \
  docker compose -f services/mmore/frozen-v1/docker-compose.mmore-v1.yml up -d mmore-rag-service
```

The compose file expects four `external: true` volumes that must be created by
hand — that omission is part of the frozen artifact and is reproduced faithfully
rather than fixed:

```bash
docker volume create engiai_mmore_cache
docker volume create engiai_mmore_uploads
docker volume create engiai_mmore_eval_uploads
docker volume create engiai_mmore_eval_cache
```

`src/tools/mmore_client.py` on `main` now speaks the **v2** async ingest API and
will not upload correctly against this v1 server. To exercise the frozen stack
end to end, check out a pre-migration commit of the client as well. Retrieval
(`POST /v1/retrieve`) is unchanged between v1 and v2 and works either way.

## Two things that will surprise you

**The index holds seven documents, not two.** Only `engibench_paper` and
`soptx_paper` are referenced by the `rag_beams2d` benchmark, but the agent's
`search_documents` tool calls `retrieve()` with no `file_ids` filter, so ranking
ran over all 267 chunks — including 100 chunks of an unrelated arXiv paper and
53 of the Andreassen 88-line paper. A rebuilt two-paper index is **not**
equivalent: the distractor set differs, which can move the top-`k=5` cut. Full
breakdown in `MANIFEST.txt` §3.

**The reranker is not in the YAML.** `retriever_config.yaml` never mentions
`BAAI/bge-reranker-base`; it comes from the `RetrieverConfig` dataclass default
and is loaded at server start regardless. The same is true of `use_web: False`.
`MANIFEST.txt` §2 lists every effective value, including the ones recorded
inside the database itself.
