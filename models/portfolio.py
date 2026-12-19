"""Pydantic models for investment portfolio validation and structured financial analysis."""

from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PortfolioItem(BaseModel):
    """Represents a single historical investment position from the input JSON.

    Note: ``purchase_price`` semantics are preserved as provided by the user's
    dataset and are not assumed to represent a split-adjusted per-share price.
    ``total_invested`` is treated as the authoritative invested capital amount.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    symbol: str = Field(..., min_length=1, max_length=20, description="Asset ticker symbol")
    sector: str = Field(..., min_length=1, max_length=100, description="Asset market sector")
    quantity: float = Field(..., gt=0, description="Quantity of units/shares/lots recorded")
    purchase_price: float = Field(
        ..., gt=0, description="Recorded purchase price field as supplied in the JSON"
    )
    total_invested: float = Field(
        ..., gt=0, description="Total historical capital invested in this position"
    )
    purchase_date: date = Field(..., description="Historical purchase date (YYYY-MM-DD)")

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("symbol must be a non-empty string")
        return cleaned

    @field_validator("sector")
    @classmethod
    def validate_sector(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("sector must be a non-empty string")
        return cleaned


class DataValidationNote(BaseModel):
    """Non-fatal validation note or financial consistency observation."""

    level: Literal["warning", "info"] = "info"
    symbol: Optional[str] = None
    message: str


class PortfolioLoadResult(BaseModel):
    """Result of loading and validating a raw JSON portfolio payload."""

    is_valid: bool
    items: list[PortfolioItem] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    notes: list[DataValidationNote] = Field(default_factory=list)
    source: Optional[str] = None


class AssetAllocation(BaseModel):
    """Aggregated allocation metrics for a unique asset symbol."""

    symbol: str
    sector: str
    total_quantity: float
    total_invested: float
    allocation_pct: float
    lot_count: int = 1
    recorded_purchase_prices: list[float] = Field(default_factory=list)
    purchase_dates: list[str] = Field(default_factory=list)


class SectorAllocation(BaseModel):
    """Aggregated allocation metrics for a market sector."""

    sector: str
    asset_count: int
    symbols: list[str]
    total_invested: float
    allocation_pct: float


class ConcentrationMetrics(BaseModel):
    """Deterministic portfolio concentration and diversification metrics."""

    largest_asset_symbol: str
    largest_asset_pct: float
    top_3_assets_pct: float
    largest_sector_name: str
    largest_sector_pct: float
    asset_hhi: float = Field(
        ..., description="Herfindahl-Hirschman Index across assets (0-10,000 scale)"
    )
    asset_concentration_level: str
    sector_hhi: float = Field(
        ..., description="Herfindahl-Hirschman Index across sectors (0-10,000 scale)"
    )
    sector_concentration_level: str
    risk_observations: list[str] = Field(default_factory=list)


class PortfolioAnalysis(BaseModel):
    """Complete deterministic financial breakdown produced from historical portfolio data."""

    total_invested_capital: float
    asset_count: int
    position_count: int
    sector_count: int
    symbols: list[str]
    sectors: list[str]
    earliest_purchase_date: str
    latest_purchase_date: str
    asset_allocations: list[AssetAllocation]
    sector_allocations: list[SectorAllocation]
    concentration: ConcentrationMetrics
    validation_notes: list[DataValidationNote] = Field(default_factory=list)
    current_market_prices_available: bool = False
    data_limitations: list[str] = Field(default_factory=list)
