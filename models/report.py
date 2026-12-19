"""Pydantic models for Tavily search results and generated investment reports."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class SearchResultItem(BaseModel):
    """Single web search result returned by Tavily."""

    title: str
    url: str
    snippet: str
    published_date: Optional[str] = None
    score: Optional[float] = None
    query: str
    category: Literal["market", "sector", "asset"]
    target: str


class SearchSummary(BaseModel):
    """Structured output of the Search Agent."""

    status: Literal["success", "partial", "failed", "skipped"]
    queries_executed: list[str] = Field(default_factory=list)
    total_results: int = 0
    results: list[SearchResultItem] = Field(default_factory=list)
    market_insights: list[SearchResultItem] = Field(default_factory=list)
    sector_insights: dict[str, list[SearchResultItem]] = Field(default_factory=dict)
    asset_insights: dict[str, list[SearchResultItem]] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    retrieved_at: str


class ReferenceItem(BaseModel):
    """Structured citation entry for the report References section."""

    title: str
    url: str
    published_date: Optional[str] = None
    category: Optional[str] = None


class ReportSection(BaseModel):
    """Individual numbered section in the structured investment report."""

    number: int = Field(..., ge=1, le=7)
    title: str
    content: str


class InvestmentReport(BaseModel):
    """Complete structured seven-section investment portfolio analysis report."""

    title: str
    generated_at: str
    generation_mode: Literal["llm", "deterministic_fallback"]
    model_used: Optional[str] = None
    disclaimer: str
    sections: list[ReportSection]
    references: list[ReferenceItem] = Field(default_factory=list)
    markdown_content: str
    key_findings: list[str] = Field(default_factory=list)
    key_risks: list[str] = Field(default_factory=list)
