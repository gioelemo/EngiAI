#!/bin/bash
# Wrapper script to handle optional papers volume mount

# Everything below is relative to the repo root, and so are the bind-mount
# sources Compose resolves from docker-compose.yml. Run from anywhere else and
# the mkdir/touch would land in the wrong tree, leaving Docker to create a
# *directory* where Milvus Lite expects its database file -- which surfaces as
# a bare "Start milvus-lite failed". Anchor to the script's own location.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

# Check if PAPERS_SOURCE_DIR is set and if the path exists
if [ -n "$PAPERS_SOURCE_DIR" ] && [ ! -d "$PAPERS_SOURCE_DIR" ]; then
    echo "⚠️  WARNING: PAPERS_SOURCE_DIR is set to '$PAPERS_SOURCE_DIR' but path does not exist."
    echo "⚠️  Switching to local fallback directory './papers'"
    export PAPERS_SOURCE_DIR="./papers"
fi

# If PAPERS_SOURCE_DIR is not set, use local fallback
if [ -z "$PAPERS_SOURCE_DIR" ]; then
    echo "ℹ️  PAPERS_SOURCE_DIR not set, using local fallback './papers'"
    export PAPERS_SOURCE_DIR="./papers"
fi

# Ensure local papers directory exists
mkdir -p ./papers

# Ensure the MMORE bind-mount targets exist. These replace the four
# `external: true` Docker volumes the old stack needed, which had to be
# created by hand with `docker volume create` -- nothing in the repo did that,
# so a fresh checkout could not start the RAG service.
mkdir -p ./data/mmore/index ./data/mmore/index-eval ./data/mmore/cache \
         ./data/mmore/uploads ./data/mmore/uploads-eval

# The Milvus Lite databases are bind-mounted as FILES (see the comment in
# docker-compose.yml). Docker creates a *directory* in place of a bind-mount
# source that does not exist, which would silently break the service, so make
# sure the files exist first. Milvus Lite initialises an empty file fine.
touch ./data/mmore/index/mmore.db ./data/mmore/index-eval/mmore.db

echo "📁 Using papers directory: $PAPERS_SOURCE_DIR"

# Run docker-compose with all arguments passed to this script
exec docker compose "$@"
