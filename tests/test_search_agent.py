"""Unit tests for Agent 2 (Search Agent) and TavilySearchClient."""

from __future__ import annotations

from agents.portfolio_agent import ReadPortfolioAgent
from agents.search_agent import SearchAgent
from config.settings import Settings
from tests.conftest import FakeTavilyTool
from tools.tavily_search import TavilySearchClient


def test_search_agent_with_mocked_tavily_responses(
    sample_portfolio_records: list[dict],
    test_settings: Settings,
) -> None:
    """Requirement 6: Executing the Search Agent with mocked Tavily API responses."""
    portfolio_result = ReadPortfolioAgent().run(portfolio_data=sample_portfolio_records)
    assert portfolio_result.analysis is not None

    fake_tool = FakeTavilyTool(
        responses={
            "Apple AAPL": {
                "results": [
                    {
                        "title": "Apple Expands AI Services Growth",
                        "url": "https://news.example.com/aapl-ai",
                        "content": "Apple reported resilient services revenue and ongoing hardware ecosystem demand.",
                        "published_date": "2026-12-10",
                        "score": 0.95,
                    }
                ]
            },
            "Technology sector": {
                "results": [
                    {
                        "title": "Technology Sector Outlook 2026",
                        "url": "https://news.example.com/tech-sector",
                        "content": "Cloud infrastructure and AI investments remain central drivers for large-cap tech.",
                        "published_date": "2026-12-08",
                        "score": 0.91,
                    }
                ]
            },
        }
    )

    client = TavilySearchClient(tool=fake_tool, settings=test_settings)
    agent = SearchAgent(tavily_client=client, settings=test_settings)
    result = agent.run(portfolio_result.analysis)

    assert result.success is True
    assert result.search_summary.status == "success"
    assert result.search_summary.total_results > 0
    assert len(result.search_summary.market_insights) >= 1
    assert "Technology" in result.search_summary.sector_insights
    assert "AAPL" in result.search_summary.asset_insights
    # Verify source URLs and publication dates are preserved
    aapl_item = result.search_summary.asset_insights["AAPL"][0]
    assert aapl_item.url == "https://news.example.com/aapl-ai"
    assert aapl_item.published_date == "2026-12-10"


def test_search_agent_handles_tavily_api_failure(
    sample_portfolio_records: list[dict],
    test_settings: Settings,
) -> None:
    """Requirement 7: Handling Tavily API failures gracefully without fabricating news."""
    portfolio_result = ReadPortfolioAgent().run(portfolio_data=sample_portfolio_records)
    assert portfolio_result.analysis is not None

    failing_tool = FakeTavilyTool(fail_with=ConnectionError("Tavily 503 Service Unavailable"))
    client = TavilySearchClient(tool=failing_tool, settings=test_settings)
    agent = SearchAgent(tavily_client=client, settings=test_settings)

    result = agent.run(portfolio_result.analysis)

    assert result.success is False
    assert result.search_summary.status == "failed"
    assert result.search_summary.total_results == 0
    assert result.search_summary.results == []
    assert len(result.errors) >= 1
    assert "503 Service Unavailable" in result.errors[0]


def test_search_agent_handles_missing_api_key(
    sample_portfolio_records: list[dict],
    test_settings: Settings,
) -> None:
    """Missing TAVILY_API_KEY fails gracefully on first attempt without crashing."""
    portfolio_result = ReadPortfolioAgent().run(portfolio_data=sample_portfolio_records)
    assert portfolio_result.analysis is not None

    # No injected mock tool and no API key in test_settings
    agent = SearchAgent(settings=test_settings)
    result = agent.run(portfolio_result.analysis)

    assert result.success is False
    assert result.search_summary.status == "failed"
    assert len(result.search_summary.queries_executed) == 1
    assert any("TAVILY_API_KEY" in err for err in result.errors)
