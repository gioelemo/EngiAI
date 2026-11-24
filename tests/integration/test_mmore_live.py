"""Contract test against a real, running MMORE service.

Every other MMORE test in this suite mocks ``requests``, which means the suite
stays green even when the upstream HTTP contract changes underneath it. That
is exactly how MMORE v1 -> v2 switching ingestion from a synchronous ``201`` to
an asynchronous ``202 + jobId`` could have reached production unnoticed: the
old client called ``raise_for_status()`` and returned, so uploads would have
"succeeded" while the document was not yet searchable.

This test exercises the real endpoints end to end. It is the gate on bumping
the pinned image (see ``services/mmore/README.md``).

Run it with::

    make test-mmore-live

It is skipped unless ``MMORE_LIVE_TESTS=true`` and the service actually
answers, so ``pytest`` and ``make test`` are unaffected.
"""

import contextlib
import os
import uuid

import pytest
import requests

from src.tools.mmore_client import (
    MMOREClient,
    MMOREDuplicateFileError,
)

pytestmark = [pytest.mark.integration, pytest.mark.slow]

if os.getenv("MMORE_LIVE_TESTS", "").lower() != "true":
    pytest.skip(
        "set MMORE_LIVE_TESTS=true with a MMORE service running "
        "(make mmore-eval-up, or "
        "./docker-compose-wrapper.sh up -d mmore-rag-service)",
        allow_module_level=True,
    )

# A phrase that cannot plausibly appear in any real indexed document, so a hit
# proves our own upload was retrieved rather than something already present.
SENTINEL = "zircon parsnip flywheel calibration constant is 8471"


@pytest.fixture(scope="module")
def client():
    """A client pointed at the live service, skipped if it is not reachable."""
    client = MMOREClient()
    if not client.health_check():
        pytest.skip(f"no MMORE service answering at {client.base_url}")
    return client


@pytest.fixture
def sentinel_file(tmp_path):
    """A small text document containing the sentinel phrase."""
    path = tmp_path / "engiai_smoke.txt"
    path.write_text(
        "EngiAI MMORE contract smoke test.\n\n"
        f"{SENTINEL}\n\n"
        "This document is uploaded and deleted by the test suite.\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def file_id(client):
    """A unique file id, removed afterwards even if the test fails."""
    fid = f"engiai-smoke-{uuid.uuid4().hex[:8]}"
    yield fid
    # Already deleted, or never created: either way there is nothing to clean.
    with contextlib.suppress(requests.HTTPError):
        client.delete_file(fid)


class TestMMORELiveContract:
    """Assert the live service still speaks the API this client expects."""

    def test_health_route_is_root(self, client):
        """GET / must return 200.

        Both ``MMOREClient.health_check`` and ``Config.mmore_enabled`` depend on
        this. If upstream ever drops the root route, the app degrades to
        "RAG unavailable" silently and plausibly -- the nastiest failure mode
        in the whole integration.
        """
        response = requests.get(f"{client.base_url}/", timeout=10)
        assert response.status_code == 200

    def test_upload_blocks_until_searchable(self, client, sentinel_file, file_id):
        """The full async ingest contract, end to end.

        Asserts that upload_file() does not return until the background job
        reports a terminal success -- i.e. that the 202 + jobId + poll cycle is
        wired correctly and the document really is queryable afterwards.
        """
        snapshot = client.upload_file(str(sentinel_file), file_id=file_id)

        assert snapshot["fileId"] == file_id
        assert "jobId" in snapshot
        assert str(snapshot.get("status", "")).lower() in {"done", "completed"}

        # Retrieval must find it immediately: if upload_file() returned early,
        # this is where it shows.
        docs = client.retrieve(SENTINEL, file_ids=[file_id], min_similarity=0.0)
        assert docs, "uploaded document was not retrievable after upload returned"
        assert any(d.metadata["source"] == file_id for d in docs)

    def test_retrieved_metadata_shape(self, client, sentinel_file, file_id):
        """Chunk metadata carries the fields the client maps into Documents."""
        client.upload_file(str(sentinel_file), file_id=file_id)

        docs = client.retrieve(SENTINEL, file_ids=[file_id], min_similarity=0.0)
        meta = docs[0].metadata

        assert meta["source"] == file_id
        assert meta["chunk_id"] is not None
        assert isinstance(meta["score"], (int, float))

    def test_duplicate_upload_conflicts(self, client, sentinel_file, file_id):
        """Re-uploading an existing fileId raises rather than silently winning."""
        client.upload_file(str(sentinel_file), file_id=file_id)

        with pytest.raises(MMOREDuplicateFileError):
            client.upload_file(str(sentinel_file), file_id=file_id)

    def test_replace_file_reuses_id(self, client, sentinel_file, file_id, tmp_path):
        """PUT replaces in place, which is how --force re-indexing works."""
        client.upload_file(str(sentinel_file), file_id=file_id)

        replacement = tmp_path / "engiai_smoke_v2.txt"
        replacement.write_text(f"{SENTINEL}\n\nRevised body text.\n", encoding="utf-8")

        snapshot = client.replace_file(str(replacement), file_id)
        assert snapshot["fileId"] == file_id

        assert file_id in client.list_files()

    def test_list_and_delete_round_trip(self, client, sentinel_file, file_id):
        """A document appears in the listing, then disappears once deleted."""
        client.upload_file(str(sentinel_file), file_id=file_id)
        assert file_id in client.list_files()

        client.delete_file(file_id)
        assert file_id not in client.list_files()

    def test_collection_name_reaches_the_service(self, client, sentinel_file, file_id):
        """A named collection is honoured, not replaced by the default one.

        MMORE ignores a request field it does not know and falls back to the
        configured collection, which is the one every other test here uses. So
        a renamed field (``/list_files`` went from ``collection_name`` to
        ``collectionName`` at 349ef06) passes them all. Asking a collection that
        does not exist for the default collection's document is what shows it.
        """
        client.upload_file(str(sentinel_file), file_id=file_id)
        assert file_id in client.list_files()

        missing = f"engiai_no_such_{uuid.uuid4().hex[:8]}"
        assert client.list_files(collection_name=missing) == []
        assert (
            client.retrieve(SENTINEL, min_similarity=0.0, collection_name=missing) == []
        )

    def test_empty_rag_hides_a_present_document(
        self, client, sentinel_file, file_id, monkeypatch
    ):
        """MMORE_EMPTY_RAG suppresses results even when the index has them.

        This is the benchmark's empty-RAG control condition. Verifying it
        against a *populated* live index is the only way to prove the mode is
        really suppressing rather than the index merely being empty.
        """
        client.upload_file(str(sentinel_file), file_id=file_id)
        assert client.retrieve(SENTINEL, min_similarity=0.0)

        monkeypatch.setenv("MMORE_EMPTY_RAG", "true")
        assert client.retrieve(SENTINEL, min_similarity=0.0) == []
        assert client.list_files() == []
