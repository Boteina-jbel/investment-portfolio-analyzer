"""Application configuration loaded securely from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseModel):
    """Typed application settings loaded from environment variables.

    API keys are never hardcoded and should never be logged or displayed in full.
    """

    app_name: str = Field(default="AI-Powered Investment Portfolio Analyzer")
    tavily_api_key: Optional[str] = Field(default=None, repr=False)
    gemini_api_key: Optional[str] = Field(default=None, repr=False)
    gemini_model: str = Field(default="gemini-2.5-flash")
    tavily_max_results: int = Field(default=4, ge=1, le=10)
    max_asset_queries: int = Field(default=5, ge=1, le=15)
    max_sector_queries: int = Field(default=4, ge=1, le=10)
    reports_dir: Path = Field(default=BASE_DIR / "reports")
    sample_portfolio_path: Path = Field(
        default=BASE_DIR / "data" / "sample_portfolio.json"
    )

    @property
    def has_tavily_key(self) -> bool:
        """Return True if a non-empty Tavily API key is configured."""
        return bool(self.tavily_api_key and self.tavily_api_key.strip())

    @property
    def has_gemini_key(self) -> bool:
        """Return True if a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    @classmethod
    def from_env(cls, env_path: Optional[Path] = None) -> "Settings":
        """Load settings from a .env file (if present) and process environment."""
        dotenv_file = env_path or (BASE_DIR / ".env")
        if dotenv_file.exists():
            load_dotenv(dotenv_path=dotenv_file, override=False)
        else:
            load_dotenv(override=False)

        tavily_key = os.getenv("TAVILY_API_KEY", "").strip() or None
        gemini_key = (
            os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip()
            or None
        )
        gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

        raw_max_results = os.getenv("TAVILY_MAX_RESULTS", "4").strip()
        try:
            tavily_max_results = max(1, min(10, int(raw_max_results)))
        except ValueError:
            tavily_max_results = 4

        return cls(
            tavily_api_key=tavily_key,
            gemini_api_key=gemini_key,
            gemini_model=gemini_model,
            tavily_max_results=tavily_max_results,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings loaded from the environment."""
    return Settings.from_env()


def clear_settings_cache() -> None:
    """Clear the cached settings (useful for tests or runtime env reloads)."""
    get_settings.cache_clear()
