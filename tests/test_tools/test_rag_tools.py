"""Tests for src/tools/rag_tools.py -- the RAG agent's tools around MMORE.

Every outside effect is faked: the MMORE client is a mock, and ``requests.get``,
the web crawler and the progress callback are patched where rag_tools looks
them up. So these are unit tests, and nothing touches the network.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests

from src.tools import rag_tools
from src.tools.rag_tools import create_rag_tools


def _tools(client=None, *, read_only=False):
    client = client or MagicMock()
    return client, {t.name: t for t in create_rag_tools(client, read_only=read_only)}


@pytest.fixture
def progress():
    """Record the (step, message) progress reports instead of sending them."""
    seen: list[tuple[str, str]] = []
    with patch.object(rag_tools, "_report_progress", lambda s, m: seen.append((s, m))):
        yield seen


# --- create_rag_tools --------------------------------------------------------


@pytest.mark.unit
def test_read_only_tools_can_only_search_and_list():
    """Evaluations index documents beforehand; the agent may only query them."""
    _, tools = _tools(read_only=True)
    assert sorted(tools) == ["list_documents", "search_documents"]


@pytest.mark.unit
def test_full_tool_set():
    _, tools = _tools()
    assert sorted(tools) == [
        "add_document",
        "add_url_to_knowledge_base",
        "delete_document",
        "list_documents",
        "search_documents",
    ]


# --- search_documents ----------------------------------------------------------


def _doc(source, score, text):
    return SimpleNamespace(
        page_content=text, metadata={"source": source, "score": score}
    )


@pytest.mark.unit
def test_search_formats_each_passage_with_source_and_relevance(monkeypatch):
    monkeypatch.setenv("MMORE_MIN_SIMILARITY", "0.4")
    client = MagicMock()
    client.retrieve.return_value = [
        _doc("engibench_paper", 0.81, "volfrac defaults to 0.35"),
        _doc("soptx_paper", 0.52, "x" * 2000),
    ]
    _, tools = _tools(client)

    out = tools["search_documents"].invoke(
        {"query": "default volfrac", "num_results": 2}
    )

    client.retrieve.assert_called_once_with(
        query="default volfrac", max_matches=2, min_similarity=0.4
    )
    assert "**Result 1** (relevance: 0.81)\nSource: engibench_paper" in out
    assert "**Result 2** (relevance: 0.52)\nSource: soptx_paper" in out
    # Long passages are cut at 1500 characters.
    assert "x" * 1500 + "..." in out and "x" * 1501 not in out
    assert out.endswith("📚 Found 2 relevant passage(s)")


@pytest.mark.unit
def test_search_with_no_matches_suggests_uploading_or_rephrasing():
    client = MagicMock()
    client.retrieve.return_value = []
    _, tools = _tools(client)

    out = tools["search_documents"].invoke({"query": "anything"})
    assert out.startswith("No relevant documents found.")


@pytest.mark.unit
def test_search_reports_an_unreachable_service_instead_of_raising():
    client = MagicMock()
    client.retrieve.side_effect = ConnectionError("mmore down")
    _, tools = _tools(client)

    assert tools["search_documents"].invoke({"query": "q"}) == (
        "Error searching documents: mmore down"
    )


# --- add_document --------------------------------------------------------------


@pytest.mark.unit
def test_add_document_uploads_under_the_file_stem(tmp_path, progress):
    paper = tmp_path / "beam_paper.pdf"
    paper.write_bytes(b"%PDF-1.4")
    client, tools = _tools()

    out = tools["add_document"].invoke({"file_path": str(paper)})

    client.upload_file.assert_called_once_with(
        file_path=str(paper), file_id="beam_paper"
    )
    assert "File ID: beam_paper" in out
    assert progress[-1][0] == "complete"


@pytest.mark.unit
def test_add_document_keeps_a_given_id(tmp_path):
    paper = tmp_path / "x.pdf"
    paper.write_bytes(b"%PDF-1.4")
    client, tools = _tools()

    tools["add_document"].invoke(
        {"file_path": str(paper), "file_id": "engibench_paper"}
    )
    assert client.upload_file.call_args.kwargs["file_id"] == "engibench_paper"


@pytest.mark.unit
def test_add_document_rejects_a_missing_file(tmp_path):
    client, tools = _tools()

    out = tools["add_document"].invoke({"file_path": str(tmp_path / "nope.pdf")})
    assert out.startswith("Error: File not found")
    client.upload_file.assert_not_called()


@pytest.mark.unit
def test_add_document_reports_an_upload_failure(tmp_path, progress):
    paper = tmp_path / "x.pdf"
    paper.write_bytes(b"%PDF-1.4")
    client = MagicMock()
    client.upload_file.side_effect = RuntimeError("ingestion failed")
    _, tools = _tools(client)

    assert tools["add_document"].invoke({"file_path": str(paper)}) == (
        "Error adding document: ingestion failed"
    )
    assert progress[-1] == ("error", "✗ Error adding document: ingestion failed")


# --- add_url_to_knowledge_base: a single download ------------------------------


def _uploads_seen(client):
    """Record each upload's file id, and whether its temp file existed then."""
    seen: list[tuple[str, bool, str]] = []

    def _upload(file_path, file_id):
        seen.append((file_id, Path(file_path).exists(), Path(file_path).suffix))

    client.upload_file.side_effect = _upload
    return seen


@pytest.mark.unit
def test_a_github_blob_url_is_fetched_raw_and_never_crawled(progress):
    client = MagicMock()
    seen = _uploads_seen(client)
    _, tools = _tools(client)
    response = MagicMock(content=b"# Beams2D\n")
    with (
        patch.object(rag_tools.requests, "get", return_value=response) as get,
        patch.object(rag_tools, "WebCrawler") as crawler,
    ):
        out = tools["add_url_to_knowledge_base"].invoke(
            {"url": "https://github.com/IDEALLab/EngiBench/blob/main/docs/beams2d.md"}
        )

    get.assert_called_once_with(
        "https://raw.githubusercontent.com/IDEALLab/EngiBench/main/docs/beams2d.md",
        timeout=30,
    )
    crawler.assert_not_called()
    # Uploaded under the file's stem, with its own extension, from a temp file
    # that existed for the upload and is gone afterwards.
    assert seen == [("beams2d", True, ".md")]
    assert "File ID: beams2d" in out and "Content size: 10 bytes" in out
    assert progress[-1][0] == "complete"


@pytest.mark.unit
def test_a_bare_site_url_uploads_as_html_named_after_the_host():
    client = MagicMock()
    seen = _uploads_seen(client)
    _, tools = _tools(client)
    with patch.object(
        rag_tools.requests, "get", return_value=MagicMock(content=b"<html/>")
    ):
        tools["add_url_to_knowledge_base"].invoke(
            {"url": "https://docs.example.org/", "crawl_subpages": False}
        )

    assert seen == [("docs_example_org", True, ".html")]


@pytest.mark.unit
def test_the_temp_file_is_removed_even_when_the_upload_fails():
    client = MagicMock()
    paths: list[str] = []

    def _upload(file_path, **_):
        paths.append(file_path)
        raise RuntimeError("ingestion failed")

    client.upload_file.side_effect = _upload
    _, tools = _tools(client)
    with patch.object(rag_tools.requests, "get", return_value=MagicMock(content=b"x")):
        out = tools["add_url_to_knowledge_base"].invoke(
            {"url": "https://example.org/a.md", "crawl_subpages": False}
        )

    assert out == "Error adding URL to knowledge base: ingestion failed"
    assert paths and not Path(paths[0]).exists()


@pytest.mark.unit
def test_an_http_error_reports_status_and_reason(progress):
    _, tools = _tools()
    error = requests.HTTPError(
        response=SimpleNamespace(status_code=404, reason="Not Found")
    )
    response = MagicMock()
    response.raise_for_status.side_effect = error
    with patch.object(rag_tools.requests, "get", return_value=response):
        out = tools["add_url_to_knowledge_base"].invoke(
            {"url": "https://example.org/missing.pdf", "crawl_subpages": False}
        )

    assert out == "Error downloading URL: 404 - Not Found"
    assert progress[-1] == ("error", "✗ HTTP error: 404")


@pytest.mark.unit
def test_a_network_failure_is_reported_not_raised():
    _, tools = _tools()
    with patch.object(
        rag_tools.requests, "get", side_effect=requests.ConnectionError("no route")
    ):
        out = tools["add_url_to_knowledge_base"].invoke(
            {"url": "https://example.org/a.pdf", "crawl_subpages": False}
        )

    assert out == "Error downloading URL: no route"


# --- add_url_to_knowledge_base: crawling a site --------------------------------


def _crawler(pages, stats=None):
    crawler = MagicMock()
    crawler.crawl.return_value = iter(pages)
    crawler.get_stats.return_value = stats or {
        "total_size_bytes": 2048,
        "max_depth_reached": 1,
    }
    return crawler


@pytest.mark.unit
def test_crawling_uploads_every_page_under_a_path_derived_id(progress):
    client = MagicMock()
    seen = _uploads_seen(client)
    _, tools = _tools(client)
    pages = [
        {"url": "https://docs.example.org/", "content": "<p>home</p>"},
        {
            "url": "https://docs.example.org/guide/install.html",
            "content": "<p>install</p>",
        },
    ]
    crawler = _crawler(pages)
    with patch.object(rag_tools, "WebCrawler", return_value=crawler) as cls:
        out = tools["add_url_to_knowledge_base"].invoke(
            {"url": "https://docs.example.org/", "max_pages": 7}
        )

    cls.assert_called_once_with(max_pages=7, max_depth=3)
    assert seen == [
        ("docs_example_org_0", True, ".html"),
        # The path's leading "/" becomes an empty segment, hence the double
        # underscore. Kept: pages already indexed carry these ids, and a new
        # scheme would make a re-crawl duplicate them instead of replacing them.
        ("docs_example_org__guide_installhtml_1", True, ".html"),
    ]
    assert "Pages indexed: 2\nFailed: 0\nTotal size: 2.0 KB\nMax depth: 1" in out
    assert progress[-1] == (
        "complete",
        "✓ Successfully indexed 2 pages - ready for queries!",
    )


@pytest.mark.unit
def test_a_given_id_prefix_leaves_the_first_page_unnumbered():
    client = MagicMock()
    seen = _uploads_seen(client)
    _, tools = _tools(client)
    pages = [
        {"url": "https://docs.example.org/", "content": "a"},
        {"url": "https://docs.example.org/api", "content": "b"},
    ]
    with patch.object(rag_tools, "WebCrawler", return_value=_crawler(pages)):
        tools["add_url_to_knowledge_base"].invoke(
            {"url": "https://docs.example.org/", "file_id": "mydocs"}
        )

    assert [s[0] for s in seen] == ["mydocs", "mydocs__api_1"]


@pytest.mark.unit
def test_one_failed_page_is_counted_and_the_rest_still_upload():
    client = MagicMock()
    calls: list[str] = []

    def _upload(file_path, file_id):
        calls.append(file_path)
        if file_id.endswith("_0"):
            raise RuntimeError("bad page")

    client.upload_file.side_effect = _upload
    _, tools = _tools(client)
    pages = [
        {"url": "https://e.org/a", "content": "a"},
        {"url": "https://e.org/b", "content": "b"},
    ]
    with patch.object(rag_tools, "WebCrawler", return_value=_crawler(pages)):
        out = tools["add_url_to_knowledge_base"].invoke({"url": "https://e.org/"})

    assert "Pages indexed: 1\nFailed: 1" in out
    # Every temp file is cleaned up, the failed page's included.
    assert len(calls) == 2 and not any(Path(p).exists() for p in calls)


@pytest.mark.unit
def test_a_site_with_no_pages_says_so():
    client, tools = _tools()
    with patch.object(rag_tools, "WebCrawler", return_value=_crawler([])):
        out = tools["add_url_to_knowledge_base"].invoke({"url": "https://e.org/"})

    assert out.startswith("No pages found at https://e.org/")
    client.upload_file.assert_not_called()


# --- list_documents / delete_document ------------------------------------------


@pytest.mark.unit
def test_list_documents_shows_each_id_and_the_count():
    client = MagicMock()
    client.list_files.return_value = ["engibench_paper", "soptx_paper"]
    _, tools = _tools(client)

    out = tools["list_documents"].invoke({})
    assert "(2 document(s))" in out
    assert "• engibench_paper\n• soptx_paper\n" in out


@pytest.mark.unit
def test_an_empty_knowledge_base_points_to_add_document():
    client = MagicMock()
    client.list_files.return_value = []
    _, tools = _tools(client)

    assert "Use 'add_document'" in tools["list_documents"].invoke({})


@pytest.mark.unit
def test_list_documents_reports_a_failure():
    client = MagicMock()
    client.list_files.side_effect = ConnectionError("mmore down")
    _, tools = _tools(client)

    assert tools["list_documents"].invoke({}) == "Error listing documents: mmore down"


@pytest.mark.unit
def test_delete_document_confirms_the_id():
    client, tools = _tools()

    assert (
        tools["delete_document"].invoke({"file_id": "old"})
        == "✓ Deleted 'old' from MMORE"
    )
    client.delete_file.assert_called_once_with("old")


@pytest.mark.unit
def test_delete_document_reports_a_failure():
    client = MagicMock()
    client.delete_file.side_effect = KeyError("old")
    _, tools = _tools(client)

    assert (
        tools["delete_document"]
        .invoke({"file_id": "old"})
        .startswith("Error deleting document:")
    )
