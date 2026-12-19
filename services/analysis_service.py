"""Deterministic financial analysis service for historical portfolio data."""

from __future__ import annotations

from collections import defaultdict

from models.portfolio import (
    AssetAllocation,
    ConcentrationMetrics,
    DataValidationNote,
    PortfolioAnalysis,
    PortfolioItem,
    SectorAllocation,
)


def _classify_hhi(hhi: float) -> str:
    """Classify concentration level using standard Herfindahl-Hirschman Index bands."""
    if hhi < 1500:
        return "Unconcentrated (Broadly Diversified)"
    if hhi <= 2500:
        return "Moderately Concentrated"
    return "Highly Concentrated"


class AnalysisService:
    """Computes verifiable, deterministic financial indicators from portfolio items.

    Strictly avoids fabricating current market prices, unrealized gains/losses,
    or return metrics when live market pricing is unavailable.
    """

    def analyze(
        self,
        items: list[PortfolioItem],
        validation_notes: list[DataValidationNote] | None = None,
    ) -> PortfolioAnalysis:
        """Compute capital totals, allocations, concentration metrics, and limitations."""
        if not items:
            raise ValueError("Cannot analyze an empty portfolio.")

        total_invested = round(sum(item.total_invested for item in items), 2)
        if total_invested <= 0:
            raise ValueError("Total invested capital must be greater than zero.")

        # Aggregate by unique asset symbol
        asset_groups: dict[str, list[PortfolioItem]] = defaultdict(list)
        for item in items:
            asset_groups[item.symbol].append(item)

        asset_allocations: list[AssetAllocation] = []
        for symbol, lots in asset_groups.items():
            asset_capital = round(sum(lot.total_invested for lot in lots), 2)
            asset_qty = round(sum(lot.quantity for lot in lots), 6)
            allocation_pct = round((asset_capital / total_invested) * 100.0, 2)
            asset_allocations.append(
                AssetAllocation(
                    symbol=symbol,
                    sector=lots[0].sector,
                    total_quantity=asset_qty,
                    total_invested=asset_capital,
                    allocation_pct=allocation_pct,
                    lot_count=len(lots),
                    recorded_purchase_prices=[lot.purchase_price for lot in lots],
                    purchase_dates=sorted(lot.purchase_date.isoformat() for lot in lots),
                )
            )

        # Sort assets descending by total invested capital
        asset_allocations.sort(key=lambda a: a.total_invested, reverse=True)

        # Aggregate by sector
        sector_groups: dict[str, list[AssetAllocation]] = defaultdict(list)
        for asset in asset_allocations:
            sector_groups[asset.sector].append(asset)

        sector_allocations: list[SectorAllocation] = []
        for sector_name, sector_assets in sector_groups.items():
            sector_capital = round(sum(a.total_invested for a in sector_assets), 2)
            sector_pct = round((sector_capital / total_invested) * 100.0, 2)
            sector_allocations.append(
                SectorAllocation(
                    sector=sector_name,
                    asset_count=len(sector_assets),
                    symbols=[a.symbol for a in sector_assets],
                    total_invested=sector_capital,
                    allocation_pct=sector_pct,
                )
            )

        sector_allocations.sort(key=lambda s: s.total_invested, reverse=True)

        # Concentration indicators (using exact unrounded weights for HHI precision)
        asset_weights_pct = [
            (a.total_invested / total_invested) * 100.0 for a in asset_allocations
        ]
        sector_weights_pct = [
            (s.total_invested / total_invested) * 100.0 for s in sector_allocations
        ]

        asset_hhi = round(sum(w**2 for w in asset_weights_pct), 2)
        sector_hhi = round(sum(w**2 for w in sector_weights_pct), 2)

        largest_asset = asset_allocations[0]
        largest_sector = sector_allocations[0]
        top_3_pct = round(
            sum(a.total_invested for a in asset_allocations[:3]) / total_invested * 100.0,
            2,
        )

        risk_observations: list[str] = []
        if largest_asset.allocation_pct >= 40.0:
            risk_observations.append(
                f"High single-asset concentration: {largest_asset.symbol} accounts for "
                f"{largest_asset.allocation_pct:.2f}% of total invested capital."
            )
        elif largest_asset.allocation_pct >= 25.0:
            risk_observations.append(
                f"Notable single-asset weight: {largest_asset.symbol} represents "
                f"{largest_asset.allocation_pct:.2f}% of total invested capital."
            )

        if largest_sector.allocation_pct >= 50.0:
            risk_observations.append(
                f"Heavy sector concentration: {largest_sector.sector} accounts for "
                f"{largest_sector.allocation_pct:.2f}% of total invested capital."
            )
        elif largest_sector.allocation_pct >= 35.0:
            risk_observations.append(
                f"Elevated sector tilt: {largest_sector.sector} represents "
                f"{largest_sector.allocation_pct:.2f}% of total invested capital."
            )

        if len(asset_allocations) < 5:
            risk_observations.append(
                f"Limited asset breadth: portfolio holds only {len(asset_allocations)} unique asset(s), "
                "which increases idiosyncratic risk."
            )

        if len(sector_allocations) < 3:
            risk_observations.append(
                f"Limited sector diversification: exposure spans only {len(sector_allocations)} sector(s)."
            )

        if not risk_observations:
            risk_observations.append(
                "Capital allocation is distributed across multiple assets and sectors "
                "without extreme single-position dominance based on historical cost basis."
            )

        concentration = ConcentrationMetrics(
            largest_asset_symbol=largest_asset.symbol,
            largest_asset_pct=largest_asset.allocation_pct,
            top_3_assets_pct=top_3_pct,
            largest_sector_name=largest_sector.sector,
            largest_sector_pct=largest_sector.allocation_pct,
            asset_hhi=asset_hhi,
            asset_concentration_level=_classify_hhi(asset_hhi),
            sector_hhi=sector_hhi,
            sector_concentration_level=_classify_hhi(sector_hhi),
            risk_observations=risk_observations,
        )

        all_dates = sorted(item.purchase_date.isoformat() for item in items)

        data_limitations = [
            "Current market prices are not included in the input JSON; therefore, current market value, unrealized profit/loss, and percentage returns cannot be calculated.",
            "All allocation percentages and concentration indices (HHI) are calculated strictly on historical invested capital (cost basis), not current market weights.",
            "Recorded purchase_price values are preserved as provided without assuming split-adjusted per-share pricing.",
            "Dividend income, brokerage fees, taxes, cash holdings, and liabilities are not present in the input dataset.",
        ]

        return PortfolioAnalysis(
            total_invested_capital=total_invested,
            asset_count=len(asset_allocations),
            position_count=len(items),
            sector_count=len(sector_allocations),
            symbols=[a.symbol for a in asset_allocations],
            sectors=[s.sector for s in sector_allocations],
            earliest_purchase_date=all_dates[0],
            latest_purchase_date=all_dates[-1],
            asset_allocations=asset_allocations,
            sector_allocations=sector_allocations,
            concentration=concentration,
            validation_notes=list(validation_notes or []),
            current_market_prices_available=False,
            data_limitations=data_limitations,
        )
