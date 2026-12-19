"""LangChain Tavily Search tool integration for financial market research."""

from __future__ import annotations

import logging
from typing import Any, Optional

from langchain_tavily import TavilySearch

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


class TavilySearchError(RuntimeError):
    """Raised when Tavily search cannot be executed due to configuration or API errors."""


def build_tavily_tool(
    api_key: Optional[str] = None,
    max_results: int = 4,
    topic: str = "finance",
    search_depth: str = "basic",
) -> TavilySearch:
    """Create a configured LangChain ``TavilySearch`` tool instance.

    Args:
        api_key: Tavily API key. If omitted, falls back to Settings.
        max_results: Maximum results per query (1..10).
        topic: Tavily search topic (e.g., ``"finance"``, ``"news"``, ``"general"``).
        search_depth: ``"basic"`` or ``"advanced"``.

    Raises:
        TavilySearchError: If no Tavily API key is available.
    """
    resolved_key = (api_key or "").strip()
    if not resolved_key:
        settings = get_settings()
        resolved_key = (settings.tavily_api_key or "").strip()

    if not resolved_key:
        raise TavilySearchError(
            "TAVILY_API_KEY is not configured. Set TAVILY_API_KEY in your .env file "
            "to enable live financial web research."
        )

    return TavilySearch(
        tavily_api_key=resolved_key,
        max_results=max_results,
        topic=topic,
        search_depth=search_depth,
        include_answer=False,
        include_raw_content=False,
    )


class TavilySearchClient:
    """Thin service wrapper around the LangChain TavilySearch tool.

    Normalizes tool responses into consistent dictionaries while preserving
    titles, URLs, snippets, scores, and publication dates when available.
    Supports dependency injection of a custom/mocked tool for automated tests.
    """

    def __init__(
        self,
        tool: Optional[Any] = None,
        settings: Optional[Settings] = None,
        topic: str = "finance",
    ) -> None:
        self._settings = settings or get_settings()
        self._tool = tool
        self._topic = topic

    def _get_tool(self) -> Any:
        if self._tool is not None:
            return self._tool
        self._tool = build_tavily_tool(
            api_key=self._settings.tavily_api_key,
            max_results=self._settings.tavily_max_results,
            topic=self._topic,
        )
        return self._tool

    def search(self, query: str) -> list[dict[str, Any]]:
        """Execute a Tavily search query and return normalized result items.

        Raises:
            TavilySearchError: If the API key is missing or the tool call fails.
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        tool = self._get_tool()
        try:
            raw_response = tool.invoke({"query": cleaned_query})
        except TavilySearchError:
            raise
        except Exception as exc:
            logger.warning("Tavily search failed for query '%s': %s", cleaned_query, exc)
            raise TavilySearchError(
                f"Tavily API request failed for query '{cleaned_query}': {exc}"
            ) from exc

        return self._normalize_response(raw_response, cleaned_query)

    @staticmethod
    def _normalize_response(raw_response: Any, query: str) -> list[dict[str, Any]]:
        """Normalize varying LangChain Tavily response shapes into a list of dicts."""
        if raw_response is None:
            return []

        if isinstance(raw_response, str):
            # Some LangChain tool errors or fallbacks return a plain string
            if "error" in raw_response.lower() or "api key" in raw_response.lower():
                raise TavilySearchError(
                    f"Tavily tool returned an error message for '{query}': {raw_response}"
                )
            return []

        if isinstance(raw_response, dict):
            if "error" in raw_response and raw_response["error"]:
                raise TavilySearchError(
                    f"Tavily API error for '{query}': {raw_response['error']}"
                )
            raw_items = raw_response.get("results", [])
        elif isinstance(raw_response, list):
            raw_items = raw_response
        else:
            return []

        normalized: list[dict[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url", "")).strip()
            snippet = str(item.get("content") or item.get("snippet") or "").strip()
            title = str(item.get("title") or url or "Untitled Source").strip()
            if not url or not snippet:
                continue

            published_date = (
                item.get("published_date")
                or item.get("publishedDate")
                or item.get("date")
            )
            if published_date is not None:
                published_date = str(published_date).strip() or None

            score_val = item.get("score")
            try:
                score = float(score_val) if score_val is not None else None
            except (TypeError, ValueError):
                score = None

            normalized.append(
                {
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "published_date": published_date,
                    "score": score,
                }
            )
        return normalized
