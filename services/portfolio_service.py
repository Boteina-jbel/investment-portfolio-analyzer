"""Portfolio loading, JSON parsing, and schema validation service."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Union

from pydantic import ValidationError

from models.portfolio import DataValidationNote, PortfolioItem, PortfolioLoadResult

REQUIRED_FIELDS = (
    "symbol",
    "sector",
    "quantity",
    "purchase_price",
    "total_invested",
    "purchase_date",
)


class PortfolioService:
    """Loads and validates investment portfolio JSON files and payloads."""

    def load_from_file(self, file_path: Union[str, Path]) -> PortfolioLoadResult:
        """Read and validate a portfolio JSON file from disk."""
        path = Path(file_path)
        if not path.exists():
            return PortfolioLoadResult(
                is_valid=False,
                errors=[f"Portfolio file not found: {path}"],
                source=str(path),
            )
        if not path.is_file():
            return PortfolioLoadResult(
                is_valid=False,
                errors=[f"Portfolio path is not a file: {path}"],
                source=str(path),
            )

        try:
            raw_text = path.read_text(encoding="utf-8")
        except OSError as exc:
            return PortfolioLoadResult(
                is_valid=False,
                errors=[f"Unable to read portfolio file '{path.name}': {exc}"],
                source=str(path),
            )

        return self.load_from_json_string(raw_text, source=str(path))

    def load_from_json_string(
        self, raw_json: str, source: str = "uploaded_json"
    ) -> PortfolioLoadResult:
        """Parse and validate a raw JSON string representing a portfolio."""
        if not raw_json or not raw_json.strip():
            return PortfolioLoadResult(
                is_valid=False,
                errors=["Portfolio JSON input is empty."],
                source=source,
            )

        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            return PortfolioLoadResult(
                is_valid=False,
                errors=[
                    f"Invalid JSON syntax at line {exc.lineno}, column {exc.colno}: {exc.msg}"
                ],
                source=source,
            )

        return self.validate_records(parsed, source=source)

    def validate_records(
        self, payload: Any, source: str = "in_memory"
    ) -> PortfolioLoadResult:
        """Validate a decoded JSON structure against PortfolioItem schema rules."""
        errors: list[str] = []
        notes: list[DataValidationNote] = []
        items: list[PortfolioItem] = []

        if not isinstance(payload, list):
            return PortfolioLoadResult(
                is_valid=False,
                errors=[
                    "Portfolio JSON root must be a JSON array (list) of investment objects."
                ],
                source=source,
            )

        if len(payload) == 0:
            return PortfolioLoadResult(
                is_valid=False,
                errors=["Portfolio JSON array is empty; at least one investment is required."],
                source=source,
            )

        today = date.today()
        seen_symbol_sectors: dict[str, str] = {}

        for idx, entry in enumerate(payload, start=1):
            if not isinstance(entry, dict):
                errors.append(
                    f"Record #{idx}: Expected a JSON object, received {type(entry).__name__}."
                )
                continue

            missing = [
                field
                for field in REQUIRED_FIELDS
                if field not in entry or entry[field] is None or entry[field] == ""
            ]
            if missing:
                errors.append(
                    f"Record #{idx}: Missing required field(s): {', '.join(missing)}."
                )
                continue

            try:
                item = PortfolioItem.model_validate(entry)
            except ValidationError as exc:
                field_msgs = []
                for err in exc.errors():
                    loc = ".".join(str(part) for part in err.get("loc", ()))
                    msg = err.get("msg", "invalid value")
                    field_msgs.append(f"{loc}: {msg}" if loc else msg)
                errors.append(f"Record #{idx}: {'; '.join(field_msgs)}.")
                continue

            items.append(item)

            # Financial consistency checks (non-fatal; preserve provided field semantics)
            expected_product = round(item.quantity * item.purchase_price, 2)
            diff = abs(expected_product - item.total_invested)
            relative_diff = diff / item.total_invested if item.total_invested > 0 else 0.0
            if diff > 0.05 and relative_diff > 0.01:
                notes.append(
                    DataValidationNote(
                        level="warning",
                        symbol=item.symbol,
                        message=(
                            f"Record #{idx} ({item.symbol}): quantity ({item.quantity}) x "
                            f"purchase_price ({item.purchase_price:,.2f}) = {expected_product:,.2f}, "
                            f"which differs from total_invested ({item.total_invested:,.2f}). "
                            "Preserved total_invested as authoritative capital and retained "
                            "purchase_price as supplied (may reflect fees, FX, or lot semantics)."
                        ),
                    )
                )

            if item.purchase_date > today:
                notes.append(
                    DataValidationNote(
                        level="warning",
                        symbol=item.symbol,
                        message=(
                            f"Record #{idx} ({item.symbol}): purchase_date "
                            f"({item.purchase_date.isoformat()}) is in the future."
                        ),
                    )
                )

            if item.symbol in seen_symbol_sectors:
                prev_sector = seen_symbol_sectors[item.symbol]
                if prev_sector != item.sector:
                    notes.append(
                        DataValidationNote(
                            level="warning",
                            symbol=item.symbol,
                            message=(
                                f"Symbol {item.symbol} appears with multiple sectors "
                                f"('{prev_sector}' and '{item.sector}'). Using '{prev_sector}' "
                                "for aggregated asset grouping."
                            ),
                        )
                    )
                else:
                    notes.append(
                        DataValidationNote(
                            level="info",
                            symbol=item.symbol,
                            message=(
                                f"Multiple purchase lots detected for {item.symbol}; "
                                "invested capital and quantities will be aggregated at the asset level."
                            ),
                        )
                    )
            else:
                seen_symbol_sectors[item.symbol] = item.sector

        if errors:
            return PortfolioLoadResult(
                is_valid=False,
                items=[],
                errors=errors,
                notes=notes,
                source=source,
            )

        return PortfolioLoadResult(
            is_valid=True,
            items=items,
            errors=[],
            notes=notes,
            source=source,
        )
