"""Shared Pytest fixtures and mock adapters (no live API credentials required)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from config.settings import Settings


class FakeTavilyTool:
    """Mock LangChain Tavily tool for offline deterministic tests."""

    def __init__(self, responses: dict[str, Any] | None = None, fail_with: Exception | None = None):
        self.responses = responses or {}
        self.fail_with = fail_with
        self.queries_called: list[str] = []

    def invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
        query = payload.get("query", "")
        self.queries_called.append(query)
        if self.fail_with is not None:
            raise self.fail_with

        for keyword, resp in self.responses.items():
            if keyword.lower() in query.lower():
                return resp

        slug = query.split()[0].lower().replace("/", "")
        return {
            "results": [
                {
                    "title": f"Market Insight for {query[:40]}",
                    "url": f"https://finance.example.com/{slug}/{len(self.queries_called)}",
                    "content": f"Recent verified market commentary regarding {query}.",
                    "published_date": "2026-12-01",
                    "score": 0.92,
                }
            ]
        }


class FakeChatModel:
    """Mock LLM returning a valid structured JSON payload for all 6 generated sections."""

    model = "fake-gemini-test"

    def __init__(self, payload: dict[str, Any] | None = None, fail_with: Exception | None = None):
        self.payload = payload
        self.fail_with = fail_with
        self.invocations: int = 0

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.invocations += 1
        if self.fail_with is not None:
            raise self.fail_with

        body = self.payload or {
            "section_1": "Broad market trends show steady macroeconomic attention on interest rates and technology earnings.",
            "section_2": "The portfolio comprises verified historical positions across multiple sectors with clear capital weights.",
            "section_3": "Capital distribution shows noticeable concentration in Technology and largest single-asset exposure.",
            "section_4": "Current market prices are unavailable; therefore, performance analysis is strictly limited to historical cost-basis indicators.",
            "section_5": "Consider monitoring single-asset concentration and diversifying new capital across underrepresented sectors.",
            "section_6": "In conclusion, this educational review highlights structural concentration and the importance of adding live pricing data.",
            "key_findings": [
                "Technology represents the largest sector weight on a historical cost basis.",
                "Current market prices are unavailable, so returns are not computed.",
            ],
            "key_risks": [
                "Single-asset concentration in the top holding increases idiosyncratic risk.",
            ],
        }
        return AIMessage(content=json.dumps(body))


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Offline settings fixture without real API credentials."""
    return Settings(
        tavily_api_key=None,
        gemini_api_key=None,
        gemini_model="gemini-2.5-flash",
        tavily_max_results=3,
        max_asset_queries=3,
        max_sector_queries=3,
        reports_dir=tmp_path / "reports",
    )


@pytest.fixture
def sample_portfolio_records() -> list[dict[str, Any]]:
    """Canonical portfolio matching the specification example."""
    return [
        {
            "symbol": "AAPL",
            "sector": "Technology",
            "quantity": 13,
            "purchase_price": 1202.57,
            "total_invested": 15633.41,
            "purchase_date": "2022-03-12",
        },
        {
            "symbol": "MSFT",
            "sector": "Technology",
            "quantity": 5,
            "purchase_price": 310.50,
            "total_invested": 1552.50,
            "purchase_date": "2023-01-15",
        },
        {
            "symbol": "JNJ",
            "sector": "Healthcare",
            "quantity": 10,
            "purchase_price": 160.00,
            "total_invested": 1600.00,
            "purchase_date": "2023-05-01",
        },
    ]


@pytest.fixture
def sample_portfolio_file(tmp_path: Path, sample_portfolio_records: list[dict[str, Any]]) -> Path:
    file_path = tmp_path / "portfolio.json"
    file_path.write_text(json.dumps(sample_portfolio_records, indent=2), encoding="utf-8")
    return file_path
