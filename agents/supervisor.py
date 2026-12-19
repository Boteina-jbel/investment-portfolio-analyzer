"""Agent 4: Team Supervisor Agent.

Acts as the central LangGraph coordinator that inspects shared state, validates
preconditions, determines which specialist agent executes next, handles errors,
and finalizes the multi-agent workflow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class SupervisorDecision:
    """Routing and status decision made by the Team Supervisor."""

    next_agent: str
    execution_status: str
    rationale: str


class SupervisorAgent:
    """Central coordinator orchestrating the multi-agent portfolio analysis workflow."""

    name: str = "supervisor"
    display_name: str = "Team Supervisor"
    description: str = (
        "Coordinates the multi-agent LangGraph workflow, validates inter-agent "
        "data dependencies, routes execution, and handles errors."
    )

    def __init__(self, max_iterations: int = 10) -> None:
        self.max_iterations = max_iterations

    def decide(self, state: dict[str, Any]) -> SupervisorDecision:
        """Determine the next workflow transition based on current GraphState."""
        iteration = int(state.get("iteration_count", 0))
        if iteration >= self.max_iterations:
            return SupervisorDecision(
                next_agent="FINISH",
                execution_status="failed",
                rationale=(
                    f"Reached maximum orchestration iterations ({self.max_iterations}); "
                    "halting to prevent an infinite loop."
                ),
            )

        portfolio_completed = bool(state.get("portfolio_completed", False))
        portfolio_failed = bool(state.get("portfolio_failed", False))
        search_completed = bool(state.get("search_completed", False))
        doc_writer_completed = bool(state.get("doc_writer_completed", False))
        doc_writer_failed = bool(state.get("doc_writer_failed", False))
        abort_on_search_error = bool(state.get("abort_on_search_error", False))

        # Step 1: Ensure portfolio has been ingested and analyzed
        if not portfolio_completed:
            return SupervisorDecision(
                next_agent="portfolio_agent",
                execution_status="running",
                rationale=(
                    "Step 1: Dispatching Read Portfolio Agent to validate JSON input "
                    "and compute structured portfolio metrics."
                ),
            )

        # Fatal guard: cannot continue without valid portfolio analysis
        if portfolio_failed or not state.get("portfolio_analysis"):
            return SupervisorDecision(
                next_agent="FINISH",
                execution_status="failed",
                rationale=(
                    "Portfolio validation/analysis failed. Halting workflow before "
                    "market research and report generation."
                ),
            )

        # Step 2: Gather market intelligence using validated portfolio data
        if not search_completed:
            return SupervisorDecision(
                next_agent="search_agent",
                execution_status="running",
                rationale=(
                    "Step 2: Portfolio data ready. Dispatching Search Agent to retrieve "
                    "relevant market, sector, and asset news via Tavily."
                ),
            )

        search_results = state.get("search_results") or {}
        if abort_on_search_error and search_results.get("status") == "failed":
            return SupervisorDecision(
                next_agent="FINISH",
                execution_status="failed",
                rationale=(
                    "Search Agent failed and abort_on_search_error is enabled. "
                    "Halting workflow before report generation."
                ),
            )

        # Step 3: Synthesize comprehensive seven-section report
        if not doc_writer_completed:
            search_status = search_results.get("status", "unknown")
            return SupervisorDecision(
                next_agent="doc_writer_agent",
                execution_status="running",
                rationale=(
                    f"Step 3: Portfolio analysis and market research (status={search_status}) "
                    "collected. Dispatching Doc Writer Agent to generate the 7-section report."
                ),
            )

        # Step 4: Finalize workflow status
        if doc_writer_failed or not state.get("report_content"):
            return SupervisorDecision(
                next_agent="FINISH",
                execution_status="failed",
                rationale="Doc Writer Agent failed to produce a report. Ending workflow with error.",
            )

        has_warnings = bool(state.get("warnings")) or bool(state.get("errors"))
        final_status = "completed_with_warnings" if has_warnings else "completed"
        return SupervisorDecision(
            next_agent="FINISH",
            execution_status=final_status,
            rationale=(
                "All specialist agents completed. Returning finalized seven-section "
                f"investment analysis report (status={final_status})."
            ),
        )
