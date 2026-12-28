#!/bin/bash
# Wrapper script to handle optional papers volume mount

# Everything below is relative to the repo root, and so are the bind-mount
# sources Compose resolves from docker-compose.yml. Run from anywhere else and
# the mkdir/touch would land in the wrong tree, leaving Docker to create a
# *directory* where Milvus Lite expects its database file -- which surfaces as
# a bare "Start milvus-lite failed". Anchor to the script's own location.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

# The papers folder Compose will mount: the shell's value if there is one,
# otherwise the one in .env, otherwise ./papers (the default in
# docker-compose.yml). Compose reads .env itself. It is read here only to check
# that the folder exists, so nothing is exported while it does: an export would
# override .env, which is how a path set only there used to be ignored.
papers_dir_from_env_file() {
    [ -f .env ] || return 0
    local value
    value=$(sed -n 's/^[[:space:]]*\(export[[:space:]][[:space:]]*\)\{0,1\}PAPERS_SOURCE_DIR[[:space:]]*=[[:space:]]*//p' .env | tail -n 1)
    case "$value" in
        \"*) value=${value#\"}; value=${value%%\"*} ;;
        \'*) value=${value#\'}; value=${value%%\'*} ;;
        *) value=$(printf '%s' "$value" | sed -e 's/[[:space:]][[:space:]]*#.*$//' -e 's/[[:space:]]*$//') ;;
    esac
    printf '%s' "$value"
}

papers_dir="${PAPERS_SOURCE_DIR-$(papers_dir_from_env_file)}"
papers_dir="${papers_dir:-./papers}"

# A folder that is missing, such as a network share that is not mounted, is
# replaced by the local one, with a warning.
case "$papers_dir" in
    "~"/*) papers_dir_on_disk="$HOME/${papers_dir#\~/}" ;;
    *) papers_dir_on_disk="$papers_dir" ;;
esac
if [ "$papers_dir" != "./papers" ] && [ ! -d "$papers_dir_on_disk" ]; then
    echo "⚠️  WARNING: PAPERS_SOURCE_DIR is set to '$papers_dir' but path does not exist."
    echo "⚠️  Switching to local fallback directory './papers'"
    papers_dir="./papers"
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

echo "📁 Using papers directory: $papers_dir"

# Run docker-compose with all arguments passed to this script
exec docker compose "$@"
