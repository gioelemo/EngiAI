#!/usr/bin/env python3
"""
Build the EngiAI RAG index from a committed manifest.

Before this script, the evaluation corpus existed only as chunks inside one
untracked Milvus Lite database: the ids `engibench_paper` and `soptx_paper`
were referenced by a comment in run_rag_benchmark_suite.sh and nothing could
recreate them. This makes the index a reproducible artifact.

The manifest (services/mmore/index_manifest.yaml) pins each document's source
URL, sha256 and file_id. Source PDFs are gitignored, so missing ones are
downloaded and checksum-verified rather than assumed present.

Usage:
    python scripts/build_mmore_index.py                     # build/refresh
    python scripts/build_mmore_index.py --force             # re-index everything
    python scripts/build_mmore_index.py --only soptx_paper  # one document
    python scripts/build_mmore_index.py --dry-run           # plan only
    python scripts/build_mmore_index.py --verify-only       # assert, do not write

    MMORE_RAG_URL=http://localhost:8001 python scripts/build_mmore_index.py

Exit status is non-zero if any document fails to index or any verification
query fails, so it is safe to use as a preflight gate.
"""

import argparse
import hashlib
import logging
import sys
from pathlib import Path
from typing import Any

import requests
import yaml
from dotenv import load_dotenv

load_dotenv()

# Add project root to path (must be before src imports)
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.import_local_papers import (  # noqa: E402
    replace_with_retry,
    upload_with_retry,
)
from src.tools import MMOREClient  # noqa: E402
from src.tools.mmore_client import empty_rag_enabled  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

DEFAULT_MANIFEST = Path("services/mmore/index_manifest.yaml")
DOWNLOAD_TIMEOUT = 120  # seconds
DOWNLOAD_CHUNK_BYTES = 1 << 16


class ManifestError(RuntimeError):
    """The manifest is malformed or a document does not match its checksum."""


def load_manifest(path: Path) -> dict[str, Any]:
    """Read and minimally validate the index manifest."""
    if not path.exists():
        msg = f"manifest not found: {path}"
        raise ManifestError(msg)

    with path.open("r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)

    documents = manifest.get("documents")
    if not documents:
        msg = f"{path} declares no documents"
        raise ManifestError(msg)

    for entry in documents:
        missing = {"file_id", "path"} - set(entry)
        if missing:
            msg = f"{path}: document entry missing {sorted(missing)}: {entry}"
            raise ManifestError(msg)

    return manifest


def sha256_of(path: Path) -> str:
    """Hash a file without reading it entirely into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(DOWNLOAD_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_source(entry: dict[str, Any], *, dry_run: bool = False) -> Path:
    """Make sure a document's PDF is on disk and matches its checksum.

    Source PDFs are gitignored, so a fresh checkout has none of them. Downloads
    the manifest's `url` when the file is absent.

    Raises:
        ManifestError: The file is missing and cannot be fetched, or its
            checksum does not match the manifest.
    """
    path = Path(entry["path"])
    expected = entry.get("sha256")

    if not path.exists():
        url = entry.get("url")
        if not url:
            msg = f"{path} is missing and the manifest gives no url to fetch it from"
            raise ManifestError(msg)
        if dry_run:
            logger.info(f"[dry-run] would download {url} -> {path}")
            return path

        logger.info(f"Downloading {entry['file_id']} from {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(url, timeout=DOWNLOAD_TIMEOUT, stream=True)
        response.raise_for_status()
        # Write to a temporary name so an interrupted download cannot leave a
        # truncated file that later looks present but fails verification.
        tmp = path.with_suffix(path.suffix + ".part")
        with tmp.open("wb") as out:
            for chunk in response.iter_content(DOWNLOAD_CHUNK_BYTES):
                out.write(chunk)
        tmp.replace(path)

    if expected:
        actual = sha256_of(path)
        if actual != expected:
            msg = (
                f"{path} does not match the manifest checksum.\n"
                f"  expected {expected}\n"
                f"  actual   {actual}\n"
                f"Indexing the wrong revision would silently change what the "
                f"agent can retrieve. Delete the file to re-download it."
            )
            raise ManifestError(msg)
        logger.debug(f"{path} checksum OK")
    else:
        logger.warning(f"{path} has no sha256 in the manifest; cannot verify it")

    return path


def build_index(
    client: MMOREClient,
    manifest: dict[str, Any],
    *,
    only: list[str] | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> int:
    """Ingest the manifest's documents. Returns a process exit code."""
    documents = manifest["documents"]
    if only:
        documents = [d for d in documents if d["file_id"] in only]
        unknown = set(only) - {d["file_id"] for d in manifest["documents"]}
        if unknown:
            logger.error(f"unknown file_id(s): {sorted(unknown)}")
            return 1

    existing = set() if dry_run else set(client.list_files())
    failures = 0

    for entry in documents:
        file_id = entry["file_id"]
        try:
            path = ensure_source(entry, dry_run=dry_run)

            if file_id in existing and not force:
                logger.info(f"{file_id} is already indexed; skipping (use --force)")
                continue

            if dry_run:
                verb = "replace" if file_id in existing else "index"
                logger.info(f"[dry-run] would {verb} {file_id} from {path}")
                continue

            if file_id in existing:
                # PUT replaces in place; a plain re-upload would 409.
                logger.info(f"Replacing {file_id} from {path}")
                replace_with_retry(client, path, file_id, label=file_id)
            else:
                logger.info(f"Indexing {file_id} from {path}")
                upload_with_retry(client, path, file_id, label=file_id)

        except Exception:
            logger.exception(f"failed to index {file_id}")
            failures += 1

    if failures:
        logger.error(f"{failures} document(s) failed to index")
        return 1
    return 0


def run_verification(client: MMOREClient, manifest: dict[str, Any]) -> int:
    """Assert the index can answer the manifest's probe queries.

    A three-hour benchmark suite silently scoring zero because the index was
    empty is exactly what this prevents.
    """
    checks = manifest.get("verify") or []
    if not checks:
        logger.warning("manifest declares no verify block; nothing to check")
        return 0

    indexed = set(client.list_files())
    required = {d["file_id"] for d in manifest["documents"]}
    missing = required - indexed
    if missing:
        logger.error(f"required documents are not indexed: {sorted(missing)}")
        return 1

    failures = 0
    for check in checks:
        query = check["query"]
        wanted = check.get("must_contain_any") or []
        docs = client.retrieve(
            query,
            file_ids=check.get("file_ids") or [],
            max_matches=check.get("max_matches", 5),
            min_similarity=0.0,
        )

        if not docs:
            logger.error(f"verify FAILED (no results): {query!r}")
            failures += 1
            continue

        haystack = "\n".join(d.page_content for d in docs)
        hit = next((w for w in wanted if w in haystack), None)
        if wanted and hit is None:
            logger.error(
                f"verify FAILED: {query!r} returned {len(docs)} chunk(s) "
                f"but none contained any of {wanted}"
            )
            failures += 1
        else:
            detail = f"found {hit!r}" if hit else f"{len(docs)} chunk(s)"
            logger.info(f"verify ok ({detail}): {query!r}")

    if failures:
        logger.error(f"{failures} verification check(s) failed")
        return 1

    logger.info(f"All {len(checks)} verification check(s) passed")
    return 0


def main() -> int:
    """Entry point. Returns a process exit code."""
    parser = argparse.ArgumentParser(
        description="Build the EngiAI RAG index from services/mmore/index_manifest.yaml",
    )
    parser.add_argument(
        "--manifest", type=Path, default=DEFAULT_MANIFEST, help="Manifest path"
    )
    parser.add_argument(
        "--mmore-url", type=str, help="MMORE base URL (default: $MMORE_RAG_URL)"
    )
    parser.add_argument(
        "--only", nargs="+", metavar="FILE_ID", help="Only process these documents"
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-index documents that already exist"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report the plan without changing anything",
    )
    parser.add_argument(
        "--verify", action="store_true", help="Run verification queries after building"
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only run verification queries; do not index. Use as a preflight.",
    )
    args = parser.parse_args()

    try:
        manifest = load_manifest(args.manifest)
    except ManifestError:
        logger.exception("manifest error")
        return 1

    # MMORE_EMPTY_RAG makes the client report an empty index no matter what is
    # actually stored, which is the point of that control condition -- but this
    # script both decides what to ingest and asserts what is present, so it
    # would re-upload everything (each 409ing) and then declare the required
    # documents missing when they are in fact indexed. Since
    # run_rag_benchmark_suite.sh gates a multi-hour run on --verify-only, a
    # stale MMORE_EMPTY_RAG=true in .env would read as a broken index.
    if empty_rag_enabled():
        logger.error(
            "MMORE_EMPTY_RAG is set, which makes the client report an empty "
            "index regardless of its real contents. This script cannot tell "
            "what is indexed while that is true. Unset it (it belongs only to "
            "`evaluate_agent.py --empty-rag`) and re-run."
        )
        return 1

    client = MMOREClient(base_url=args.mmore_url)

    if not args.dry_run and not client.health_check():
        logger.error(
            f"no MMORE service answering at {client.base_url}. "
            f"Start it with `make docker-up` (port 8000) or "
            f"`make mmore-eval-up` (port 8001)."
        )
        return 1

    if args.verify_only:
        return run_verification(client, manifest)

    exit_code = build_index(
        client, manifest, only=args.only, force=args.force, dry_run=args.dry_run
    )
    if exit_code == 0 and args.verify and not args.dry_run:
        exit_code = run_verification(client, manifest)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
