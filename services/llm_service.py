"""LLM provider service for Gemini integration via LangChain."""

from __future__ import annotations

from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from config.settings import Settings, get_settings


class LLMConfigurationError(RuntimeError):
    """Raised when an LLM client cannot be initialized."""


def build_gemini_llm(
    settings: Optional[Settings] = None,
    temperature: float = 0.2,
) -> BaseChatModel:
    """Create a configured ``ChatGoogleGenerativeAI`` client.

    Args:
        settings: Optional Settings override.
        temperature: Sampling temperature (kept low for factual financial analysis).

    Raises:
        LLMConfigurationError: If ``GEMINI_API_KEY`` is not configured.
    """
    cfg = settings or get_settings()
    if not cfg.has_gemini_key:
        raise LLMConfigurationError(
            "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in your .env file "
            "to enable Gemini-powered report generation."
        )

    return ChatGoogleGenerativeAI(
        model=cfg.gemini_model,
        google_api_key=cfg.gemini_api_key,
        temperature=temperature,
    )
