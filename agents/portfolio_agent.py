"""Agent 1: Read Portfolio Agent.

Reads, validates, and analyzes the user's JSON investment portfolio using
PortfolioService and AnalysisService, producing structured data for downstream agents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from models.portfolio import PortfolioAnalysis, PortfolioItem
from services.analysis_service import AnalysisService
from services.portfolio_service import PortfolioService


@dataclass
class PortfolioAgentResult:
    """Structured output returned by ReadPortfolioAgent."""

    success: bool
    items: list[PortfolioItem]
    analysis: Optional[PortfolioAnalysis]
    errors: list[str]
    warnings: list[str]
    summary: str


class ReadPortfolioAgent:
    """Specialized agent responsible for portfolio ingestion, validation, and analysis."""

    name: str = "portfolio_agent"
    display_name: str = "Read Portfolio Agent"
    description: str = (
        "Reads and validates the JSON investment portfolio, preserves historical field "
        "semantics, and calculates invested capital, sector/asset allocations, and concentration."
    )

    def __init__(
        self,
        portfolio_service: Optional[PortfolioService] = None,
        analysis_service: Optional[AnalysisService] = None,
    ) -> None:
        self._portfolio_service = portfolio_service or PortfolioService()
        self._analysis_service = analysis_service or AnalysisService()

    def run(
        self,
        portfolio_path: Optional[str] = None,
        portfolio_raw_json: Optional[str] = None,
        portfolio_data: Optional[list[dict[str, Any]]] = None,
    ) -> PortfolioAgentResult:
        """Load, validate, and compute deterministic indicators for a portfolio."""
        if portfolio_raw_json is not None:
            load_result = self._portfolio_service.load_from_json_string(
                portfolio_raw_json,
                source=portfolio_path or "uploaded_json",
            )
        elif portfolio_path:
            load_result = self._portfolio_service.load_from_file(portfolio_path)
        elif portfolio_data is not None:
            load_result = self._portfolio_service.validate_records(
                portfolio_data, source="in_memory"
            )
        else:
            return PortfolioAgentResult(
                success=False,
                items=[],
                analysis=None,
                errors=[
                    "No portfolio source provided. Supply a JSON file path, raw JSON string, or records."
                ],
                warnings=[],
                summary="Failed: no portfolio input provided.",
            )

        warnings = [
            note.message for note in load_result.notes if note.level == "warning"
        ]

        if not load_result.is_valid:
            return PortfolioAgentResult(
                success=False,
                items=[],
                analysis=None,
                errors=load_result.errors,
                warnings=warnings,
                summary=f"Validation failed with {len(load_result.errors)} error(s).",
            )

        try:
            analysis = self._analysis_service.analyze(
                load_result.items,
                validation_notes=load_result.notes,
            )
        except Exception as exc:
            return PortfolioAgentResult(
                success=False,
                items=[],
                analysis=None,
                errors=[f"Financial analysis calculation error: {exc}"],
                warnings=warnings,
                summary="Failed while computing portfolio financial metrics.",
            )

        summary = (
            f"Validated {analysis.position_count} position(s) across {analysis.asset_count} "
            f"unique asset(s) and {analysis.sector_count} sector(s). "
            f"Total invested capital: ${analysis.total_invested_capital:,.2f}. "
            f"Largest holding: {analysis.concentration.largest_asset_symbol} "
            f"({analysis.concentration.largest_asset_pct:.2f}%)."
        )

        return PortfolioAgentResult(
            success=True,
            items=load_result.items,
            analysis=analysis,
            errors=[],
            warnings=warnings,
            summary=summary,
        )
