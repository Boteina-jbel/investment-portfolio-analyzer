"""Typed shared state schema for the LangGraph multi-agent workflow."""

from __future__ import annotations

from typing import Any, Optional, TypedDict


class AgentStatusRecord(TypedDict):
    """Execution status snapshot for an individual agent displayed in the UI."""

    name: str
    display_name: str
    description: str
    status: str  # pending | running | completed | completed_with_warnings | failed | skipped
    summary: str
    updated_at: str


class AgentTraceEvent(TypedDict):
    """Chronological execution event emitted by each LangGraph node."""

    step: int
    agent: str
    display_name: str
    status: str
    message: str
    timestamp: str


class GraphState(TypedDict, total=False):
    """Shared typed state passed between all nodes in the LangGraph StateGraph."""

    # Inputs
    user_query: str
    portfolio_path: Optional[str]
    portfolio_raw_json: Optional[str]
    abort_on_search_error: bool

    # Agent 1 (Read Portfolio Agent) outputs
    portfolio_data: list[dict[str, Any]]
    portfolio_analysis: Optional[dict[str, Any]]
    portfolio_completed: bool
    portfolio_failed: bool

    # Agent 2 (Search Agent) outputs
    search_results: Optional[dict[str, Any]]
    search_completed: bool

    # Agent 3 (Doc Writer Agent) outputs
    report: Optional[dict[str, Any]]
    report_content: str
    doc_writer_completed: bool
    doc_writer_failed: bool

    # Agent 4 (Team Supervisor) orchestration metadata
    next_agent: str
    execution_status: str  # pending | running | completed | completed_with_warnings | failed
    iteration_count: int
    supervisor_decisions: list[str]

    # Observability & error tracking
    errors: list[str]
    warnings: list[str]
    agent_statuses: dict[str, AgentStatusRecord]
    agent_trace: list[AgentTraceEvent]


def create_initial_state(
    user_query: str = "Analyze my investment portfolio and generate a comprehensive report.",
    portfolio_path: Optional[str] = None,
    portfolio_raw_json: Optional[str] = None,
    portfolio_data: Optional[list[dict[str, Any]]] = None,
    abort_on_search_error: bool = False,
) -> GraphState:
    """Create a clean, initialized GraphState ready for LangGraph execution."""
    initial_statuses: dict[str, AgentStatusRecord] = {
        "supervisor": {
            "name": "supervisor",
            "display_name": "Team Supervisor",
            "description": "Coordinates the multi-agent workflow and routes tasks.",
            "status": "pending",
            "summary": "Waiting to start orchestration.",
            "updated_at": "",
        },
        "portfolio_agent": {
            "name": "portfolio_agent",
            "display_name": "Read Portfolio Agent",
            "description": "Validates JSON holdings and computes portfolio allocations and concentration.",
            "status": "pending",
            "summary": "Waiting for Supervisor dispatch.",
            "updated_at": "",
        },
        "search_agent": {
            "name": "search_agent",
            "display_name": "Search Agent",
            "description": "Researches market trends, sector news, and portfolio assets via Tavily.",
            "status": "pending",
            "summary": "Waiting for portfolio data.",
            "updated_at": "",
        },
        "doc_writer_agent": {
            "name": "doc_writer_agent",
            "display_name": "Doc Writer Agent",
            "description": "Synthesizes the structured seven-section report for Markdown and PDF export.",
            "status": "pending",
            "summary": "Waiting for portfolio analysis and market insights.",
            "updated_at": "",
        },
    }

    state: GraphState = {
        "user_query": user_query,
        "portfolio_path": portfolio_path,
        "portfolio_raw_json": portfolio_raw_json,
        "abort_on_search_error": abort_on_search_error,
        "portfolio_data": portfolio_data if portfolio_data is not None else [],
        "portfolio_analysis": None,
        "portfolio_completed": False,
        "portfolio_failed": False,
        "search_results": None,
        "search_completed": False,
        "report": None,
        "report_content": "",
        "doc_writer_completed": False,
        "doc_writer_failed": False,
        "next_agent": "supervisor",
        "execution_status": "pending",
        "iteration_count": 0,
        "supervisor_decisions": [],
        "errors": [],
        "warnings": [],
        "agent_statuses": initial_statuses,
        "agent_trace": [],
    }
    return state
