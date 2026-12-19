"""Unit tests for Agent 1 (Read Portfolio Agent), PortfolioService, and AnalysisService."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.portfolio_agent import ReadPortfolioAgent


def test_read_valid_json_portfolio(sample_portfolio_file: Path) -> None:
    """Requirement 1 & 4: Reading a valid JSON portfolio and calculating total invested capital."""
    agent = ReadPortfolioAgent()
    result = agent.run(portfolio_path=str(sample_portfolio_file))

    assert result.success is True
    assert result.errors == []
    assert result.analysis is not None
    assert result.analysis.asset_count == 3
    assert result.analysis.position_count == 3
    assert result.analysis.sector_count == 2
    assert result.analysis.total_invested_capital == pytest.approx(18785.91, rel=1e-4)
    assert result.analysis.current_market_prices_available is False


def test_handle_invalid_json_file(tmp_path: Path) -> None:
    """Requirement 2: Handling an invalid/malformed JSON file gracefully."""
    bad_file = tmp_path / "broken.json"
    bad_file.write_text('[{"symbol": "AAPL", "sector": "Technology", ', encoding="utf-8")

    agent = ReadPortfolioAgent()
    result = agent.run(portfolio_path=str(bad_file))

    assert result.success is False
    assert result.analysis is None
    assert any("Invalid JSON syntax" in err for err in result.errors)


def test_handle_nonexistent_file(tmp_path: Path) -> None:
    """Missing file path produces a clear error."""
    agent = ReadPortfolioAgent()
    result = agent.run(portfolio_path=str(tmp_path / "does_not_exist.json"))

    assert result.success is False
    assert any("not found" in err.lower() for err in result.errors)


def test_detect_missing_required_fields() -> None:
    """Requirement 3: Detecting missing required fields in portfolio JSON."""
    incomplete_json = json.dumps(
        [
            {
                "symbol": "AAPL",
                "sector": "Technology",
                "quantity": 10,
                # missing purchase_price, total_invested, purchase_date
            }
        ]
    )

    agent = ReadPortfolioAgent()
    result = agent.run(portfolio_raw_json=incomplete_json)

    assert result.success is False
    assert result.analysis is None
    assert len(result.errors) == 1
    assert "purchase_price" in result.errors[0]
    assert "total_invested" in result.errors[0]
    assert "purchase_date" in result.errors[0]


def test_calculate_sector_allocation_and_concentration(sample_portfolio_file: Path) -> None:
    """Requirement 5: Calculating sector allocation percentages and concentration metrics."""
    agent = ReadPortfolioAgent()
    result = agent.run(portfolio_path=str(sample_portfolio_file))

    assert result.success is True
    assert result.analysis is not None

    sector_map = {s.sector: s for s in result.analysis.sector_allocations}
    # Technology = 15633.41 + 1552.50 = 17185.91 / 18785.91 = 91.48%
    assert sector_map["Technology"].total_invested == pytest.approx(17185.91, rel=1e-4)
    assert sector_map["Technology"].allocation_pct == pytest.approx(91.48, abs=0.02)
    assert sector_map["Healthcare"].total_invested == pytest.approx(1600.00, rel=1e-4)
    assert sector_map["Healthcare"].allocation_pct == pytest.approx(8.52, abs=0.02)

    assert result.analysis.concentration.largest_asset_symbol == "AAPL"
    assert result.analysis.concentration.largest_sector_name == "Technology"
    assert result.analysis.concentration.sector_hhi > 2500


def test_preserves_purchase_price_semantics_with_warning_note() -> None:
    """Do not overwrite total_invested when quantity * purchase_price differs; log a note."""
    payload = json.dumps(
        [
            {
                "symbol": "AAPL",
                "sector": "Technology",
                "quantity": 10,
                "purchase_price": 150.00,
                "total_invested": 1625.00,  # e.g. includes fees or lot convention
                "purchase_date": "2023-04-10",
            }
        ]
    )

    agent = ReadPortfolioAgent()
    result = agent.run(portfolio_raw_json=payload)

    assert result.success is True
    assert result.analysis is not None
    assert result.analysis.total_invested_capital == pytest.approx(1625.00)
    assert result.items[0].purchase_price == pytest.approx(150.00)
    assert len(result.warnings) == 1
    assert "Preserved total_invested" in result.warnings[0]


def test_aggregates_multiple_lots_for_same_symbol() -> None:
    """Multiple purchases of the same ticker are aggregated accurately at the asset level."""
    payload = json.dumps(
        [
            {
                "symbol": "msft",
                "sector": "Technology",
                "quantity": 5,
                "purchase_price": 300.00,
                "total_invested": 1500.00,
                "purchase_date": "2022-05-01",
            },
            {
                "symbol": "MSFT",
                "sector": "Technology",
                "quantity": 10,
                "purchase_price": 350.00,
                "total_invested": 3500.00,
                "purchase_date": "2023-08-15",
            },
        ]
    )

    agent = ReadPortfolioAgent()
    result = agent.run(portfolio_raw_json=payload)

    assert result.success is True
    assert result.analysis is not None
    assert result.analysis.asset_count == 1
    assert result.analysis.position_count == 2
    assert result.analysis.total_invested_capital == pytest.approx(5000.00)
    msft = result.analysis.asset_allocations[0]
    assert msft.symbol == "MSFT"
    assert msft.lot_count == 2
    assert msft.total_quantity == pytest.approx(15.0)
    assert msft.allocation_pct == pytest.approx(100.0)
