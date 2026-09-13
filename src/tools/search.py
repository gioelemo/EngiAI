"""
Search tools for web search capabilities.
"""

import logging
from typing import Any

from ddgs import DDGS
from langchain_core.tools import BaseTool, StructuredTool
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field

from config import config

logger = logging.getLogger(__name__)


class WebSearchInput(BaseModel):
    """Input accepted by the provider-neutral web-search tool."""

    query: str = Field(description="A specific query to search for on the web")


def _search_error(provider: str, error: Exception) -> list[dict[str, str]]:
    """Return a recoverable tool result instead of crashing the agent graph."""
    logger.warning("%s web search failed: %s", provider, error)
    return [
        {
            "error": (
                f"{provider} web search is temporarily unavailable. "
                "Try again later or refine the query."
            )
        }
    ]


def _create_duckduckgo_tool(max_results: int) -> BaseTool:
    """Create the keyless DuckDuckGo search implementation."""

    def search_duckduckgo(query: str) -> list[dict[str, str]]:
        if not query.strip():
            return [{"error": "A non-empty web-search query is required."}]

        for attempt in range(2):
            try:
                results = DDGS(timeout=config.search_timeout_seconds).text(
                    query,
                    region=config.search_region,
                    safesearch="moderate",
                    max_results=max_results,
                    backend="duckduckgo",
                )
                break
            except Exception as error:  # Search failures must not abort the graph.
                if attempt == 1:
                    return _search_error("DuckDuckGo", error)
                logger.info("Retrying DuckDuckGo search after: %s", error)

        return [
            {
                "title": str(result.get("title", "")),
                "url": str(result.get("href", "")),
                "snippet": str(result.get("body", "")),
            }
            for result in results
        ]

    return StructuredTool.from_function(
        func=search_duckduckgo,
        name="web_search",
        description=(
            "Search the public web with DuckDuckGo. Returns titles, URLs, and "
            "short snippets. Cite the returned URLs in the answer."
        ),
        args_schema=WebSearchInput,
    )


def _create_tavily_tool(max_results: int) -> BaseTool:
    """Create the optional Tavily implementation behind the same tool contract."""
    if not config.tavily_api_key:
        raise ValueError("TAVILY_API_KEY must be set when SEARCH_PROVIDER=tavily")

    tavily = TavilySearch(
        api_key=config.tavily_api_key,
        max_results=max_results,
    )

    def search_tavily(query: str) -> Any:
        if not query.strip():
            return [{"error": "A non-empty web-search query is required."}]
        try:
            return tavily.invoke({"query": query})
        except Exception as error:  # Search failures must not abort the conversation.
            return _search_error("Tavily", error)

    return StructuredTool.from_function(
        func=search_tavily,
        name="web_search",
        description=(
            "Search the public web with Tavily. Returns sources and content. "
            "Cite the returned URLs in the answer."
        ),
        args_schema=WebSearchInput,
    )


def create_search_tool(max_results: int = 5) -> BaseTool:
    """Create a web-search tool using the configured provider.

    Args:
        max_results: Maximum number of search results to return

    Returns:
        Provider-neutral LangChain search tool
    """
    if max_results <= 0:
        raise ValueError("max_results must be positive")
    if config.search_provider == "duckduckgo":
        return _create_duckduckgo_tool(max_results)
    if config.search_provider == "tavily":
        return _create_tavily_tool(max_results)
    raise ValueError(f"Unsupported search provider: {config.search_provider}")
