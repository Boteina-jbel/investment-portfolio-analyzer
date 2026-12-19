"""Agent 2: Search Agent.

Uses the LangChain Tavily Search tool to retrieve recent financial market news,
sector developments, economic factors, and company-specific insights for the
assets present in the analyzed portfolio.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from config.settings import Settings, get_settings
from models.portfolio import PortfolioAnalysis
from models.report import SearchResultItem, SearchSummary
from tools.tavily_search import TavilySearchClient, TavilySearchError

# Common ticker-to-company hints to improve search precision without assuming coverage
COMMON_COMPANY_NAMES: dict[str, str] = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "AMZN": "Amazon",
    "GOOGL": "Alphabet Google",
    "GOOG": "Alphabet Google",
    "META": "Meta Platforms",
    "NVDA": "NVIDIA",
    "TSLA": "Tesla",
    "JNJ": "Johnson & Johnson",
    "JPM": "JPMorgan Chase",
    "XOM": "Exxon Mobil",
    "V": "Visa",
    "MA": "Mastercard",
    "PG": "Procter & Gamble",
    "UNH": "UnitedHealth Group",
    "HD": "Home Depot",
    "BAC": "Bank of America",
    "KO": "Coca-Cola",
    "PEP": "PepsiCo",
    "DIS": "Walt Disney",
    "NFLX": "Netflix",
    "INTC": "Intel",
    "AMD": "AMD",
    "COST": "Costco",
    "WMT": "Walmart",
}


@dataclass
class SearchAgentResult:
    """Structured output returned by SearchAgent."""

    success: bool
    search_summary: SearchSummary
    errors: list[str]
    warnings: list[str]
    summary: str


class SearchAgent:
    """Specialized agent responsible for live financial research via Tavily."""

    name: str = "search_agent"
    display_name: str = "Search Agent"
    description: str = (
        "Queries the Tavily financial search API for recent macroeconomic trends, "
        "sector developments, and company news relevant to the portfolio holdings."
    )

    def __init__(
        self,
        tavily_client: Optional[TavilySearchClient] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = tavily_client or TavilySearchClient(settings=self._settings)

    def build_queries(
        self,
        analysis: PortfolioAnalysis,
        user_query: Optional[str] = None,
    ) -> list[tuple[str, str, str]]:
        """Generate targeted (category, target, query) tuples from portfolio data."""
        queries: list[tuple[str, str, str]] = []

        # 1. Broad market & macroeconomic landscape
        market_query = (
            "stock market outlook macroeconomic trends inflation interest rates "
            "economic developments"
        )
        if user_query and len(user_query.strip()) > 3:
            # Keep market query grounded and focused
            market_query = f"{market_query} investment risks"
        queries.append(("market", "Market Landscape", market_query))

        # 2. Sector-level developments (ordered by portfolio sector allocation weight)
        for sector in analysis.sector_allocations[: self._settings.max_sector_queries]:
            sector_query = (
                f"{sector.sector} sector stock market trends outlook risks recent developments"
            )
            queries.append(("sector", sector.sector, sector_query))

        # 3. Asset-level company news (ordered by portfolio asset allocation weight)
        for asset in analysis.asset_allocations[: self._settings.max_asset_queries]:
            company_hint = COMMON_COMPANY_NAMES.get(asset.symbol, "")
            label = f"{company_hint} {asset.symbol}".strip()
            asset_query = (
                f"{label} stock recent news earnings business outlook risks"
            )
            queries.append(("asset", asset.symbol, asset_query))

        return queries

    def run(
        self,
        analysis: PortfolioAnalysis,
        user_query: Optional[str] = None,
    ) -> SearchAgentResult:
        """Execute targeted Tavily searches and return structured, deduplicated results."""
        retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        planned_queries = self.build_queries(analysis, user_query=user_query)

        executed_queries: list[str] = []
        all_results: list[SearchResultItem] = []
        market_insights: list[SearchResultItem] = []
        sector_insights: dict[str, list[SearchResultItem]] = {}
        asset_insights: dict[str, list[SearchResultItem]] = {}
        seen_urls: set[str] = set()
        errors: list[str] = []
        warnings: list[str] = []

        for category, target, query in planned_queries:
            executed_queries.append(query)
            try:
                raw_items = self._client.search(query)
            except TavilySearchError as exc:
                err_msg = str(exc)
                errors.append(err_msg)
                # Abort remaining queries immediately if API key is missing or unauthorized
                lower_err = err_msg.lower()
                if (
                    "tavily_api_key is not configured" in lower_err
                    or "unauthorized" in lower_err
                    or "invalid api key" in lower_err
                    or "401" in lower_err
                ):
                    break
                continue
            except Exception as exc:
                errors.append(f"Unexpected error searching '{query}': {exc}")
                continue

            for item in raw_items:
                url = item["url"]
                result_obj = SearchResultItem(
                    title=item["title"],
                    url=url,
                    snippet=item["snippet"],
                    published_date=item.get("published_date"),
                    score=item.get("score"),
                    query=query,
                    category=category,  # type: ignore[arg-type]
                    target=target,
                )

                if category == "market":
                    market_insights.append(result_obj)
                elif category == "sector":
                    sector_insights.setdefault(target, []).append(result_obj)
                elif category == "asset":
                    asset_insights.setdefault(target, []).append(result_obj)

                if url not in seen_urls:
                    seen_urls.add(url)
                    all_results.append(result_obj)

        # Determine final search status
        if all_results and not errors:
            status = "success"
            summary = (
                f"Retrieved {len(all_results)} unique source(s) across "
                f"{len(executed_queries)} Tavily search query(ies)."
            )
            success = True
        elif all_results and errors:
            status = "partial"
            warnings.extend(errors)
            summary = (
                f"Retrieved {len(all_results)} unique source(s) with "
                f"{len(errors)} partial search error(s)."
            )
            success = True
        else:
            status = "failed"
            if not errors:
                errors.append("Tavily search returned no relevant results.")
            warnings.append(
                "Live market research unavailable; downstream report will rely strictly "
                "on verified portfolio data without fabricating market news."
            )
            summary = (
                f"Search failed or returned no sources ({len(errors)} error(s)). "
                "Continuing with explicit data limitation disclosure."
            )
            success = False

        search_summary = SearchSummary(
            status=status,  # type: ignore[arg-type]
            queries_executed=executed_queries,
            total_results=len(all_results),
            results=all_results,
            market_insights=market_insights,
            sector_insights=sector_insights,
            asset_insights=asset_insights,
            errors=errors,
            retrieved_at=retrieved_at,
        )

        return SearchAgentResult(
            success=success,
            search_summary=search_summary,
            errors=errors,
            warnings=warnings,
            summary=summary,
        )
