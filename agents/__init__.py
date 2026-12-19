"""Multi-agent package containing the four specialized agents."""

from agents.doc_writer_agent import (
    EDUCATIONAL_DISCLAIMER,
    MANDATORY_SECTIONS,
    DocWriterAgent,
    DocWriterResult,
)
from agents.portfolio_agent import PortfolioAgentResult, ReadPortfolioAgent
from agents.search_agent import SearchAgent, SearchAgentResult
from agents.supervisor import SupervisorAgent, SupervisorDecision

__all__ = [
    "DocWriterAgent",
    "DocWriterResult",
    "EDUCATIONAL_DISCLAIMER",
    "MANDATORY_SECTIONS",
    "PortfolioAgentResult",
    "ReadPortfolioAgent",
    "SearchAgent",
    "SearchAgentResult",
    "SupervisorAgent",
    "SupervisorDecision",
]
