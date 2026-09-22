"""Tests for provider-neutral web search tools."""

from unittest.mock import MagicMock, patch

import pytest
import requests

from src.tools import search as search_module


@pytest.mark.unit
def test_keyless_fallback_backends_are_available():
    """Catch disabled DDGS engines instead of silently losing fallback coverage."""
    engines = search_module.DDGS()._get_engines(
        "text", search_module.KEYLESS_FALLBACK_BACKENDS
    )
    assert {engine.name for engine in engines} == set(
        search_module.KEYLESS_FALLBACK_BACKENDS.split(",")
    )
    assert len({engine.provider for engine in engines}) >= 2


@pytest.mark.unit
def test_duckduckgo_is_the_default_search_tool():
    """DuckDuckGo results are normalized to a stable agent-facing contract."""
    response = MagicMock()
    response.text = """
        <table>
          <tr><td>1.</td><td><a class="result-link"
            href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fresult">
            Example result</a></td></tr>
          <tr><td></td><td class="result-snippet">A useful snippet.</td></tr>
          <tr><td></td><td><span class="link-text">example.com</span></td></tr>
        </table>
    """

    with (
        patch.object(search_module.config, "search_provider", "duckduckgo"),
        patch.object(search_module.config, "search_region", "ch-de"),
        patch.object(search_module.config, "search_timeout_seconds", 7),
        patch.object(search_module.requests, "get", return_value=response) as get,
        patch.object(search_module, "DDGS") as ddgs_class,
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
    get.assert_called_once_with(
        search_module.DUCKDUCKGO_LITE_URL,
        params={"q": "engineering design", "kl": "ch-de"},
        headers={"User-Agent": search_module.SEARCH_USER_AGENT},
        timeout=7,
    )
    ddgs_class.assert_not_called()


@pytest.mark.unit
def test_duckduckgo_uses_free_fallback_when_lite_is_blocked():
    """A blocked DuckDuckGo endpoint falls back without paid API credits."""
    ddgs = MagicMock()
    ddgs.text.return_value = [
        {
            "title": "Fallback result",
            "href": "https://example.com/fallback",
            "body": "Fallback snippet.",
        }
    ]

    with (
        patch.object(search_module.config, "search_provider", "duckduckgo"),
        patch.object(
            search_module.requests,
            "get",
            side_effect=requests.RequestException("blocked"),
        ) as get,
        patch.object(search_module, "DDGS", return_value=ddgs),
    ):
        result = search_module.create_search_tool(max_results=2).invoke(
            {"query": "engineering design"}
        )

    assert result[0]["url"] == "https://example.com/fallback"
    assert get.call_count == 2
    ddgs.text.assert_called_once_with(
        "engineering design",
        region=search_module.config.search_region,
        safesearch="moderate",
        max_results=2,
        backend=search_module.KEYLESS_FALLBACK_BACKENDS,
    )


@pytest.mark.unit
def test_duckduckgo_failure_is_recoverable():
    """A provider outage returns a tool result instead of aborting the graph."""
    ddgs = MagicMock()
    ddgs.text.side_effect = RuntimeError("rate limited")

    with (
        patch.object(search_module.config, "search_provider", "duckduckgo"),
        patch.object(
            search_module.requests,
            "get",
            side_effect=requests.RequestException("blocked"),
        ) as get,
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
    assert get.call_count == 2
    assert ddgs.text.call_count == 1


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
