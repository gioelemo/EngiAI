#!/usr/bin/env bash
# Vercel's "Ignored Build Step" (`ignoreCommand` in vercel.json): exit 0 skips
# the deployment, exit 1 builds it.
#
# The docs build is the repository's only check that the documentation still
# builds, so it stays on every pull request that could change the result. About
# half the pull requests cannot: Dependabot's bumps touch uv.lock and
# pyproject.toml, which the docs build never reads (it installs the unpinned
# docs/requirements.txt), and tests, CI and the macOS app are not part of it.
#
# Every uncertain case builds, so the worst this script can do is what Vercel
# did before it existed.
set -u

# Everything the docs build reads: the Sphinx sources and build script, the
# images under assets/, the modules autodoc imports (conf.py puts the root and
# services/ on sys.path), and the Vercel configuration itself.
DOCS_INPUTS=(docs assets src services benchmarks config.py vercel.json .vercelignore)

# Overridable so tests can point it at a local repository.
REPO_URL="${DOCS_IGNORE_REPO_URL:-https://github.com/${VERCEL_GIT_REPO_OWNER:-gioelemo}/${VERCEL_GIT_REPO_SLUG:-EngiAI}.git}"

build() { echo "--> building the docs: $1"; exit 1; }
skip() { echo "--> skipping the docs build: $1"; exit 0; }

have_commit() { git cat-file -e "$1^{commit}" 2>/dev/null; }

# Decide against a base commit: build if any docs input differs from it.
decide() {
    if git diff --quiet "$1" HEAD -- "${DOCS_INPUTS[@]}"; then
        skip "no docs input changed since $2"
    else
        build "docs inputs changed since $2"
    fi
}

if [ "${VERCEL_ENV:-}" = "production" ]; then
    build "production deployment"
fi

# A later push to a pull request: compare with the last commit Vercel deployed
# on this branch, so every commit since then counts, not only the newest one.
previous="${VERCEL_GIT_PREVIOUS_SHA:-}"
if [ -n "$previous" ]; then
    have_commit "$previous" || git fetch --quiet --depth=1 "$REPO_URL" "$previous" 2>/dev/null
    if have_commit "$previous"; then
        decide "$previous" "the last deployment (${previous:0:8})"
    fi
fi

# A branch's first deployment: compare with main's tip. Changes main made since
# the branch started also count, so this can only err towards building.
if git fetch --quiet --depth=1 "$REPO_URL" main 2>/dev/null && have_commit FETCH_HEAD; then
    decide FETCH_HEAD "main"
fi

build "could not find a commit to compare with"
