"""Tests for provider-neutral web search tools."""

from unittest.mock import MagicMock, patch

import pytest

from src.tools import search as search_module


@pytest.mark.unit
def test_duckduckgo_is_the_default_search_tool():
    """DuckDuckGo results are normalized to a stable agent-facing contract."""
    ddgs = MagicMock()
    ddgs.text.return_value = [
        {
            "title": "Example result",
            "href": "https://example.com/result",
            "body": "A useful snippet.",
        }
    ]

    with (
        patch.object(search_module.config, "search_provider", "duckduckgo"),
        patch.object(search_module.config, "search_region", "ch-de"),
        patch.object(search_module.config, "search_timeout_seconds", 7),
        patch.object(search_module, "DDGS", return_value=ddgs) as ddgs_class,
    ):
        tool = search_module.create_search_tool(max_results=3)
        result = tool.invoke({"query": "engineering design"})

    assert tool.name == "web_search"
    assert result == [
        {
            "title": "Example result",
            "url": "https://example.com/result",
            "snippet": "A useful snippet.",
        }
    ]
    ddgs_class.assert_called_once_with(timeout=7)
    ddgs.text.assert_called_once_with(
        "engineering design",
        region="ch-de",
        safesearch="moderate",
        max_results=3,
        backend="duckduckgo",
    )


@pytest.mark.unit
def test_duckduckgo_failure_is_recoverable():
    """A provider outage returns a tool result instead of aborting the graph."""
    ddgs = MagicMock()
    ddgs.text.side_effect = RuntimeError("rate limited")

    with (
        patch.object(search_module.config, "search_provider", "duckduckgo"),
        patch.object(search_module, "DDGS", return_value=ddgs),
    ):
        result = search_module.create_search_tool().invoke({"query": "test"})

    assert result == [
        {
            "error": (
                "DuckDuckGo web search is temporarily unavailable. "
                "Try again later or refine the query."
            )
        }
    ]
    assert ddgs.text.call_count == 2


@pytest.mark.unit
def test_tavily_remains_available_as_an_opt_in():
    """Tavily uses the same public tool name when explicitly configured."""
    tavily = MagicMock()
    tavily.invoke.return_value = {"results": [{"url": "https://example.com"}]}

    with (
        patch.object(search_module.config, "search_provider", "tavily"),
        patch.object(search_module.config, "tavily_api_key", "tvly-test"),
        patch.object(search_module, "TavilySearch", return_value=tavily) as factory,
    ):
        tool = search_module.create_search_tool(max_results=4)
        result = tool.invoke({"query": "test query"})

    assert tool.name == "web_search"
    assert result == {"results": [{"url": "https://example.com"}]}
    factory.assert_called_once_with(api_key="tvly-test", max_results=4)
    tavily.invoke.assert_called_once_with({"query": "test query"})


@pytest.mark.unit
def test_tavily_requires_a_key():
    """Misconfigured paid search fails clearly at tool construction."""
    with (
        patch.object(search_module.config, "search_provider", "tavily"),
        patch.object(search_module.config, "tavily_api_key", ""),
        pytest.raises(ValueError, match="TAVILY_API_KEY"),
    ):
        search_module.create_search_tool()


@pytest.mark.unit
def test_search_rejects_non_positive_result_limit():
    """Invalid result limits fail before contacting a provider."""
    with pytest.raises(ValueError, match="max_results"):
        search_module.create_search_tool(max_results=0)
