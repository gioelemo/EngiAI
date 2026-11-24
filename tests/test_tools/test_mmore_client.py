"""
Tests for MMORE client.

Tests multimodal RAG service client functionality.
"""

import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import requests
from langchain_core.documents import Document

from src.tools.mmore_client import (
    MMOREClient,
    MMOREDuplicateFileError,
    MMOREFileNotFoundError,
    MMOREIndexingError,
    MMOREIndexingTimeoutError,
    default_min_similarity,
    get_mmore_progress_callback,
    set_mmore_progress_callback,
)


@pytest.fixture
def mmore_client():
    """Create MMORE client instance."""
    return MMOREClient(base_url="http://test-mmore:8000", poll_interval=0.001)


def _accepted(job_id="job-1", file_id="test-file"):
    """Mock the 202 MMORE v2 returns from POST /v1/files."""
    response = Mock()
    response.status_code = 202
    response.json.return_value = {"jobId": job_id, "fileId": file_id}
    return response


def _job(status="done", job_id="job-1", file_id="test-file", **extra):
    """Mock a GET /v1/jobs/{jobId} snapshot."""
    response = Mock()
    response.status_code = 200
    response.json.return_value = {
        "jobId": job_id,
        "fileId": file_id,
        "filename": "test.txt",
        "status": status,
        "device": "cpu",
        "result": {"chunks": 3} if status == "done" else None,
        "error": None,
        **extra,
    }
    return response


@pytest.fixture
def temp_file():
    """Create temporary file for testing."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("Test content for MMORE upload")
        temp_path = Path(f.name)

    yield temp_path

    # Cleanup
    if temp_path.exists():
        temp_path.unlink()


class TestMMOREClientInitialization:
    """Test MMORE client initialization."""

    def test_init_with_custom_url(self):
        """Test initialization with custom base URL."""
        client = MMOREClient(base_url="http://custom:9000")

        assert client.base_url == "http://custom:9000"

    def test_init_with_trailing_slash(self):
        """Test that trailing slash is stripped from URL."""
        client = MMOREClient(base_url="http://test:8000/")

        assert client.base_url == "http://test:8000"

    def test_init_with_env_var(self, monkeypatch):
        """Test initialization from environment variable."""
        monkeypatch.setenv("MMORE_RAG_URL", "http://env-mmore:7000")

        client = MMOREClient()

        assert client.base_url == "http://env-mmore:7000"

    def test_init_default_url(self, monkeypatch):
        """Test initialization with default URL when no env var."""
        monkeypatch.delenv("MMORE_RAG_URL", raising=False)

        client = MMOREClient()

        assert client.base_url == "http://localhost:8000"


class TestMMOREHealthCheck:
    """Test MMORE health check functionality."""

    def test_health_check_success(self, mmore_client):
        """Test successful health check."""
        with patch("requests.get") as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_get.return_value = mock_response

            result = mmore_client.health_check()

            assert result is True
            mock_get.assert_called_once_with("http://test-mmore:8000/", timeout=5)

    def test_health_check_failure_non_200(self, mmore_client):
        """Test health check with non-200 status."""
        with patch("requests.get") as mock_get:
            mock_response = Mock()
            mock_response.status_code = 500
            mock_get.return_value = mock_response

            result = mmore_client.health_check()

            assert result is False

    def test_health_check_connection_error(self, mmore_client):
        """Test health check with connection error."""
        with patch("requests.get") as mock_get:
            mock_get.side_effect = requests.ConnectionError("Connection refused")

            result = mmore_client.health_check()

            assert result is False

    def test_health_check_timeout(self, mmore_client):
        """Test health check with timeout."""
        with patch("requests.get") as mock_get:
            mock_get.side_effect = requests.Timeout("Request timeout")

            result = mmore_client.health_check()

            assert result is False


class TestMMOREFileUpload:
    """Test MMORE file upload functionality.

    MMORE v2 answers POST /v1/files with 202 and a job id, then indexes on a
    background queue. upload_file() polls that job so callers keep the
    synchronous "returns implies searchable" contract.
    """

    def test_upload_file_success(self, mmore_client, temp_file):
        """Test successful file upload."""
        with (
            patch("requests.post", return_value=_accepted()) as mock_post,
            patch("requests.get", return_value=_job("done")) as mock_get,
        ):
            result = mmore_client.upload_file(str(temp_file))

            assert result["fileId"] == "test-file"
            assert result["status"] == "done"
            assert result["result"]["chunks"] == 3
            mock_post.assert_called_once()
            # The job must actually be polled, not assumed complete.
            assert mock_get.call_args[0][0] == "http://test-mmore:8000/v1/jobs/job-1"

    def test_upload_file_not_found(self, mmore_client):
        """Test upload with non-existent file."""
        with pytest.raises(MMOREFileNotFoundError):
            mmore_client.upload_file("/nonexistent/file.pdf")

    def test_upload_file_with_custom_id(self, mmore_client, temp_file):
        """Test upload with custom file ID."""
        with (
            patch(
                "requests.post", return_value=_accepted(file_id="custom-id")
            ) as mock_post,
            patch("requests.get", return_value=_job(file_id="custom-id")),
        ):
            result = mmore_client.upload_file(str(temp_file), file_id="custom-id")

            assert result["fileId"] == "custom-id"
            # Verify fileId was sent in request data
            call_kwargs = mock_post.call_args[1]
            assert call_kwargs["data"]["fileId"] == "custom-id"

    def test_upload_file_http_error(self, mmore_client, temp_file):
        """Test upload with HTTP error response."""
        with patch("requests.post") as mock_post:
            mock_response = Mock()
            mock_response.status_code = 500
            mock_response.raise_for_status.side_effect = requests.HTTPError(
                "Server error"
            )
            mock_post.return_value = mock_response

            with pytest.raises(requests.HTTPError):
                mmore_client.upload_file(str(temp_file))

    def test_upload_file_polls_until_terminal(self, mmore_client, temp_file):
        """Intermediate job states keep the call blocking until 'done'."""
        with (
            patch("requests.post", return_value=_accepted()),
            patch(
                "requests.get",
                side_effect=[_job("queued"), _job("processing"), _job("done")],
            ) as mock_get,
        ):
            result = mmore_client.upload_file(str(temp_file))

            assert result["status"] == "done"
            assert mock_get.call_count == 3

    def test_upload_file_unknown_status_is_not_success(self, temp_file):
        """A status upstream might add later must not be read as completion."""
        client = MMOREClient(
            base_url="http://test-mmore:8000", index_timeout=0.01, poll_interval=0.001
        )
        with (
            patch("requests.post", return_value=_accepted()),
            patch("requests.get", return_value=_job("chunking")),
            pytest.raises(MMOREIndexingTimeoutError),
        ):
            client.upload_file(str(temp_file))

    def test_upload_file_job_failed_raises(self, mmore_client, temp_file):
        """A failed indexing job surfaces the server's error detail."""
        with (
            patch("requests.post", return_value=_accepted()),
            patch(
                "requests.get",
                return_value=_job("failed", error="unsupported media type"),
            ),
            pytest.raises(MMOREIndexingError, match="unsupported media type"),
        ):
            mmore_client.upload_file(str(temp_file))

    def test_upload_file_poll_timeout_raises(self, temp_file):
        """A job that never finishes raises rather than hanging forever."""
        client = MMOREClient(
            base_url="http://test-mmore:8000", index_timeout=0.01, poll_interval=0.001
        )
        with (
            patch("requests.post", return_value=_accepted()),
            patch("requests.get", return_value=_job("processing")),
            pytest.raises(MMOREIndexingTimeoutError),
        ):
            client.upload_file(str(temp_file))

    def test_poll_tolerates_transient_errors(self, mmore_client, temp_file):
        """A dropped connection mid-poll must not fail a healthy upload.

        Indexing a large PDF takes minutes and job records are in-memory, so
        treating one blip as fatal would abort work that is progressing fine.
        """
        with (
            patch("requests.post", return_value=_accepted()),
            patch(
                "requests.get",
                side_effect=[
                    requests.ConnectionError("blip"),
                    _job("processing"),
                    requests.ConnectionError("blip"),
                    _job("done"),
                ],
            ),
        ):
            result = mmore_client.upload_file(str(temp_file))

        assert result["status"] == "done"

    def test_poll_gives_up_on_persistent_errors(self, mmore_client, temp_file):
        """Errors that do not clear still surface rather than looping forever."""
        with (
            patch("requests.post", return_value=_accepted()),
            patch("requests.get", side_effect=requests.ConnectionError("down")),
            pytest.raises(requests.ConnectionError),
        ):
            mmore_client.upload_file(str(temp_file))

    def test_poll_backoff_cannot_stay_at_zero(self, temp_file):
        """A zero poll interval must not busy-spin against the server.

        Backoff is multiplicative, and 0 * 1.5 is still 0, so without a floor
        a caller passing poll_interval=0 would issue back-to-back requests for
        the entire timeout -- 900s of them by default. The first sleep still
        honours the caller's interval; every one after that is floored.
        """
        client = MMOREClient(
            base_url="http://test-mmore:8000", index_timeout=0.5, poll_interval=0
        )
        with (
            patch("requests.post", return_value=_accepted()),
            patch("requests.get", return_value=_job("processing")) as mock_get,
            pytest.raises(MMOREIndexingTimeoutError),
        ):
            client.upload_file(str(temp_file))

        # Floored at 50ms over a 500ms budget: a couple of dozen polls at the
        # very most. Unfloored this was ~700 polls per 10ms.
        assert mock_get.call_count < 30

    def test_upload_file_duplicate_raises(self, mmore_client, temp_file):
        """409 means the fileId is already indexed; do not poll a job."""
        conflict = Mock()
        conflict.status_code = 409
        conflict.json.return_value = {"detail": "File with ID dup already exists"}

        with (
            patch("requests.post", return_value=conflict),
            patch("requests.get") as mock_get,
        ):
            with pytest.raises(MMOREDuplicateFileError) as exc_info:
                mmore_client.upload_file(str(temp_file), file_id="dup")

            assert exc_info.value.file_id == "dup"
            mock_get.assert_not_called()

    def test_duplicate_error_is_catchable_as_http_error(self, mmore_client, temp_file):
        """Existing broad `except requests.HTTPError` handlers keep working."""
        conflict = Mock()
        conflict.status_code = 409

        with (
            patch("requests.post", return_value=conflict),
            pytest.raises(requests.HTTPError),
        ):
            mmore_client.upload_file(str(temp_file), file_id="dup")

    def test_upload_file_no_wait_skips_polling(self, mmore_client, temp_file):
        """wait=False returns the acceptance payload without polling."""
        with (
            patch("requests.post", return_value=_accepted()),
            patch("requests.get") as mock_get,
        ):
            result = mmore_client.upload_file(str(temp_file), wait=False)

            assert result["jobId"] == "job-1"
            mock_get.assert_not_called()

    def test_upload_file_without_job_id_assumes_synchronous(
        self, mmore_client, temp_file
    ):
        """A server that indexed inline has no job to poll."""
        inline = Mock()
        inline.status_code = 201
        inline.json.return_value = {"fileId": "test-file", "status": "success"}

        with (
            patch("requests.post", return_value=inline),
            patch("requests.get") as mock_get,
        ):
            result = mmore_client.upload_file(str(temp_file))

            assert result["fileId"] == "test-file"
            mock_get.assert_not_called()

    def test_upload_file_with_progress_callback(self, mmore_client, temp_file):
        """Test upload with progress callback."""
        progress_calls = []

        def progress_cb(step, message):
            progress_calls.append((step, message))

        set_mmore_progress_callback(progress_cb)

        try:
            with (
                patch("requests.post", return_value=_accepted()),
                patch("requests.get", side_effect=[_job("processing"), _job("done")]),
            ):
                mmore_client.upload_file(str(temp_file))

            steps = [step for step, _ in progress_calls]
            assert steps[0] == "prepare"
            assert steps[1] == "upload"
            # "process" reuses the icon the Streamlit UI already renders.
            assert "process" in steps
            # Progress is reported on status transitions, not on every poll,
            # so a long job does not flood the UI.
            assert steps.count("process") == 2
        finally:
            set_mmore_progress_callback(None)


class TestMMOREReplaceFile:
    """Test in-place replacement via PUT /v1/files/{fileId}."""

    def test_replace_file_success(self, mmore_client, temp_file):
        """Replacing reuses the fileId and waits for re-indexing."""
        accepted = Mock()
        accepted.status_code = 202
        accepted.json.return_value = {"jobId": "job-9", "fileId": "engibench_paper"}

        with (
            patch("requests.put", return_value=accepted) as mock_put,
            patch("requests.get", return_value=_job(file_id="engibench_paper")),
        ):
            result = mmore_client.replace_file(str(temp_file), "engibench_paper")

            assert result["fileId"] == "engibench_paper"
            assert (
                mock_put.call_args[0][0]
                == "http://test-mmore:8000/v1/files/engibench_paper"
            )

    def test_replace_file_not_found_locally(self, mmore_client):
        """A missing local file fails before any request is made."""
        with pytest.raises(MMOREFileNotFoundError):
            mmore_client.replace_file("/nonexistent/file.pdf", "some-id")


class TestMMORERetrieve:
    """Test MMORE document retrieval functionality."""

    def test_retrieve_success(self, mmore_client):
        """Test successful document retrieval."""
        with patch("requests.post") as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = [
                {
                    "content": "Test content",
                    "fileId": "doc1",
                    "chunkId": "chunk1",
                    "similarity": 0.95,
                    "metadata": {"page": 1},
                }
            ]
            mock_post.return_value = mock_response

            docs = mmore_client.retrieve("test query")

            assert len(docs) == 1
            assert isinstance(docs[0], Document)
            assert docs[0].page_content == "Test content"
            assert docs[0].metadata["source"] == "doc1"
            assert docs[0].metadata["score"] == 0.95

    def test_retrieve_flattens_v2_nested_metadata(self, mmore_client):
        """v2 nests positions under first/last; flat `page` must survive.

        Splatting the raw v2 metadata would bury dicts under first/last and
        drop the flat `page` key that existing consumers read.
        """
        with patch("requests.post") as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = [
                {
                    "content": "Test content",
                    "fileId": "doc1",
                    "chunkId": "chunk1",
                    "similarity": 0.95,
                    "filePath": "papers/doc1.pdf",
                    "metadata": {
                        "first": {"page": 7, "paragraph": 2},
                        "last": {"page": 8, "paragraph": 1},
                    },
                }
            ]
            mock_post.return_value = mock_response

            docs = mmore_client.retrieve("test query")

            meta = docs[0].metadata
            assert meta["file_path"] == "papers/doc1.pdf"
            assert meta["page"] == 7
            assert meta["paragraph"] == 2
            # The raw v2 structure is preserved alongside the flat keys.
            assert meta["first"] == {"page": 7, "paragraph": 2}
            assert meta["last"] == {"page": 8, "paragraph": 1}

    def test_retrieve_empty_rag_short_circuits(self, mmore_client, monkeypatch):
        """MMORE_EMPTY_RAG must return nothing without touching the network.

        This is the entire empty-RAG arm of the benchmark's three-condition
        design: the tools stay available, but the index answers nothing.
        """
        monkeypatch.setenv("MMORE_EMPTY_RAG", "true")

        with patch("requests.post") as mock_post:
            assert mmore_client.retrieve("anything") == []
            mock_post.assert_not_called()

    def test_retrieve_with_file_ids(self, mmore_client):
        """Test retrieval restricted to specific file IDs."""
        with patch("requests.post") as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = []
            mock_post.return_value = mock_response

            mmore_client.retrieve("query", file_ids=["doc1", "doc2"])

            # Verify fileIds were sent in request
            call_kwargs = mock_post.call_args[1]
            payload = call_kwargs["json"]
            assert payload["fileIds"] == ["doc1", "doc2"]

    def test_retrieve_with_parameters(self, mmore_client):
        """Test retrieval with custom parameters."""
        with patch("requests.post") as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = []
            mock_post.return_value = mock_response

            mmore_client.retrieve("query", max_matches=10, min_similarity=0.7)

            # Verify parameters were sent
            call_kwargs = mock_post.call_args[1]
            payload = call_kwargs["json"]
            assert payload["maxMatches"] == 10
            assert payload["minSimilarity"] == 0.7

    def test_retrieve_dict_response(self, mmore_client):
        """Test retrieval when response is dict with docs key."""
        with patch("requests.post") as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "docs": [
                    {
                        "content": "Content",
                        "fileId": "doc1",
                        "score": 0.8,
                    }
                ]
            }
            mock_post.return_value = mock_response

            docs = mmore_client.retrieve("query")

            assert len(docs) == 1
            assert docs[0].page_content == "Content"

    def test_retrieve_http_error(self, mmore_client):
        """Test retrieval with HTTP error."""
        with patch("requests.post") as mock_post:
            mock_response = Mock()
            mock_response.status_code = 500
            mock_response.raise_for_status.side_effect = requests.HTTPError("Error")
            mock_post.return_value = mock_response

            with pytest.raises(requests.HTTPError):
                mmore_client.retrieve("query")

    def test_retrieve_empty_results(self, mmore_client):
        """Test retrieval with no results."""
        with patch("requests.post") as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = []
            mock_post.return_value = mock_response

            docs = mmore_client.retrieve("query")

            assert len(docs) == 0


class TestMinSimilarityKnob:
    """MMORE_MIN_SIMILARITY must actually reach the search tool.

    It was documented in .env.example and troubleshooting as a tunable floor
    while both call sites hardcoded 0.3, so someone following the
    "retrieval returns nothing" runbook would set it, see no change, and
    wrongly rule the threshold out.
    """

    def test_default_when_unset(self, monkeypatch):
        monkeypatch.delenv("MMORE_MIN_SIMILARITY", raising=False)
        assert default_min_similarity() == 0.3

    def test_override(self, monkeypatch):
        monkeypatch.setenv("MMORE_MIN_SIMILARITY", "0.05")
        assert default_min_similarity() == 0.05

    def test_garbage_falls_back_rather_than_crashing(self, monkeypatch):
        monkeypatch.setenv("MMORE_MIN_SIMILARITY", "not-a-number")
        assert default_min_similarity() == 0.3

    def test_search_documents_uses_the_override(self, monkeypatch):
        """End to end through the tool the agent actually calls."""
        from src.tools.rag_tools import create_rag_tools

        monkeypatch.setenv("MMORE_MIN_SIMILARITY", "0.11")
        client = Mock()
        client.retrieve.return_value = []
        search = create_rag_tools(client, read_only=True)[0]

        search.invoke({"query": "anything"})

        assert client.retrieve.call_args[1]["min_similarity"] == 0.11


class TestMMOREListFiles:
    """Test MMORE file listing. Previously had no coverage at all."""

    def test_list_files_extracts_ids(self, mmore_client):
        """Entries are {"id", "filename"} objects; extract the ids."""
        with patch("requests.get") as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = [
                {"id": "engibench_paper", "filename": "2508.00831v2.pdf"},
                {"id": "soptx_paper", "filename": "2505.02438v1.pdf"},
            ]
            mock_get.return_value = mock_response

            assert mmore_client.list_files() == ["engibench_paper", "soptx_paper"]
            assert mock_get.call_args[1]["params"] == {"collectionName": "my_docs"}

    def test_list_files_passes_collection_and_limit(self, mmore_client):
        """The collection and limit reach the query string, as MMORE names them."""
        with patch("requests.get") as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = []
            mock_get.return_value = mock_response

            mmore_client.list_files(collection_name="other_docs", limit=50)

            assert mock_get.call_args[1]["params"] == {
                "collectionName": "other_docs",
                "limit": 50,
            }

    def test_list_files_tolerates_shape_drift(self, mmore_client):
        """Bare strings and the fileId spelling must not crash the listing."""
        with patch("requests.get") as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = [
                "plain_string_id",
                {"fileId": "alternate_spelling"},
                {"id": "normal"},
                {"filename": "no-id-at-all.pdf"},
            ]
            mock_get.return_value = mock_response

            assert mmore_client.list_files() == [
                "plain_string_id",
                "alternate_spelling",
                "normal",
            ]

    def test_list_files_empty_rag_short_circuits(self, mmore_client, monkeypatch):
        """MMORE_EMPTY_RAG hides the index from listing too."""
        monkeypatch.setenv("MMORE_EMPTY_RAG", "true")

        with patch("requests.get") as mock_get:
            assert mmore_client.list_files() == []
            mock_get.assert_not_called()


class TestMMOREDeleteFile:
    """Test MMORE file deletion functionality."""

    def test_delete_file_success(self, mmore_client):
        """Test successful file deletion."""
        with patch("requests.delete") as mock_delete:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"status": "deleted"}
            mock_delete.return_value = mock_response

            result = mmore_client.delete_file("test-file")

            assert result["status"] == "deleted"
            mock_delete.assert_called_once_with(
                "http://test-mmore:8000/v1/files/test-file", timeout=30
            )

    def test_delete_file_http_error(self, mmore_client):
        """Test deletion with HTTP error."""
        with patch("requests.delete") as mock_delete:
            mock_response = Mock()
            mock_response.status_code = 404
            mock_response.raise_for_status.side_effect = requests.HTTPError("Not found")
            mock_delete.return_value = mock_response

            with pytest.raises(requests.HTTPError):
                mmore_client.delete_file("nonexistent")


class TestProgressCallback:
    """Test progress callback functionality."""

    def test_set_and_get_callback(self):
        """Test setting and getting progress callback."""
        callback = Mock()

        set_mmore_progress_callback(callback)

        assert get_mmore_progress_callback() == callback

        # Clear callback
        set_mmore_progress_callback(None)
        assert get_mmore_progress_callback() is None

    def test_callback_not_called_when_not_set(self, mmore_client, temp_file):
        """Test that progress isn't reported when callback not set."""
        set_mmore_progress_callback(None)

        with patch("requests.post") as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"fileId": "test"}
            mock_post.return_value = mock_response

            # Should not raise error even without callback
            mmore_client.upload_file(str(temp_file))
