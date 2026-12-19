"""LangGraph node implementations binding the four agents to GraphState."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from agents.doc_writer_agent import DocWriterAgent
from agents.portfolio_agent import ReadPortfolioAgent
from agents.search_agent import SearchAgent
from agents.supervisor import SupervisorAgent
from graph.state import AgentStatusRecord, AgentTraceEvent, GraphState
from models.portfolio import PortfolioAnalysis
from models.report import SearchSummary


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _update_status(
    state: GraphState,
    agent_key: str,
    display_name: str,
    description: str,
    status: str,
    summary: str,
) -> tuple[dict[str, AgentStatusRecord], list[AgentTraceEvent]]:
    """Return updated copies of agent_statuses and agent_trace."""
    now = _utc_now()
    statuses = dict(state.get("agent_statuses") or {})
    statuses[agent_key] = {
        "name": agent_key,
        "display_name": display_name,
        "description": description,
        "status": status,
        "summary": summary,
        "updated_at": now,
    }
    trace = list(state.get("agent_trace") or [])
    trace.append(
        {
            "step": len(trace) + 1,
            "agent": agent_key,
            "display_name": display_name,
            "status": status,
            "message": summary,
            "timestamp": now,
        }
    )
    return statuses, trace


def make_supervisor_node(
    supervisor: SupervisorAgent,
) -> Callable[[GraphState], dict[str, Any]]:
    """Create the LangGraph node function for Agent 4 (Team Supervisor)."""

    def supervisor_node(state: GraphState) -> dict[str, Any]:
        decision = supervisor.decide(dict(state))
        iteration = int(state.get("iteration_count", 0)) + 1
        decisions = list(state.get("supervisor_decisions") or [])
        decisions.append(f"[Step {iteration}] -> {decision.next_agent}: {decision.rationale}")

        if decision.next_agent == "FINISH":
            sup_status = decision.execution_status
        else:
            sup_status = "running"

        statuses, trace = _update_status(
            state=state,
            agent_key=supervisor.name,
            display_name=supervisor.display_name,
            description=supervisor.description,
            status=sup_status,
            summary=decision.rationale,
        )

        # If halting early due to portfolio failure, mark unexecuted downstream agents skipped
        if decision.next_agent == "FINISH" and decision.execution_status == "failed":
            now = _utc_now()
            for downstream_key in ("search_agent", "doc_writer_agent"):
                if (
                    downstream_key in statuses
                    and statuses[downstream_key]["status"] == "pending"
                ):
                    statuses[downstream_key] = {
                        **statuses[downstream_key],
                        "status": "skipped",
                        "summary": "Skipped because upstream workflow step failed.",
                        "updated_at": now,
                    }

        return {
            "next_agent": decision.next_agent,
            "execution_status": decision.execution_status,
            "iteration_count": iteration,
            "supervisor_decisions": decisions,
            "agent_statuses": statuses,
            "agent_trace": trace,
        }

    return supervisor_node


def make_portfolio_node(
    portfolio_agent: ReadPortfolioAgent,
) -> Callable[[GraphState], dict[str, Any]]:
    """Create the LangGraph node function for Agent 1 (Read Portfolio Agent)."""

    def portfolio_node(state: GraphState) -> dict[str, Any]:
        existing_data = state.get("portfolio_data") or None
        result = portfolio_agent.run(
            portfolio_path=state.get("portfolio_path"),
            portfolio_raw_json=state.get("portfolio_raw_json"),
            portfolio_data=existing_data,
        )

        errors = list(state.get("errors") or [])
        warnings = list(state.get("warnings") or [])
        errors.extend(result.errors)
        warnings.extend(result.warnings)

        if result.success and result.analysis is not None:
            status = "completed_with_warnings" if result.warnings else "completed"
            statuses, trace = _update_status(
                state=state,
                agent_key=portfolio_agent.name,
                display_name=portfolio_agent.display_name,
                description=portfolio_agent.description,
                status=status,
                summary=result.summary,
            )
            return {
                "portfolio_data": [
                    item.model_dump(mode="json") for item in result.items
                ],
                "portfolio_analysis": result.analysis.model_dump(mode="json"),
                "portfolio_completed": True,
                "portfolio_failed": False,
                "errors": errors,
                "warnings": warnings,
                "agent_statuses": statuses,
                "agent_trace": trace,
            }

        statuses, trace = _update_status(
            state=state,
            agent_key=portfolio_agent.name,
            display_name=portfolio_agent.display_name,
            description=portfolio_agent.description,
            status="failed",
            summary=result.summary,
        )
        return {
            "portfolio_data": [],
            "portfolio_analysis": None,
            "portfolio_completed": True,
            "portfolio_failed": True,
            "errors": errors,
            "warnings": warnings,
            "agent_statuses": statuses,
            "agent_trace": trace,
        }

    return portfolio_node


def make_search_node(
    search_agent: SearchAgent,
) -> Callable[[GraphState], dict[str, Any]]:
    """Create the LangGraph node function for Agent 2 (Search Agent)."""

    def search_node(state: GraphState) -> dict[str, Any]:
        raw_analysis = state.get("portfolio_analysis")
        errors = list(state.get("errors") or [])
        warnings = list(state.get("warnings") or [])

        if not raw_analysis:
            msg = "Search Agent could not run because portfolio_analysis is missing."
            errors.append(msg)
            statuses, trace = _update_status(
                state=state,
                agent_key=search_agent.name,
                display_name=search_agent.display_name,
                description=search_agent.description,
                status="failed",
                summary=msg,
            )
            return {
                "search_results": {
                    "status": "failed",
                    "queries_executed": [],
                    "total_results": 0,
                    "results": [],
                    "market_insights": [],
                    "sector_insights": {},
                    "asset_insights": {},
                    "errors": [msg],
                    "retrieved_at": _utc_now(),
                },
                "search_completed": True,
                "errors": errors,
                "warnings": warnings,
                "agent_statuses": statuses,
                "agent_trace": trace,
            }

        analysis = PortfolioAnalysis.model_validate(raw_analysis)
        result = search_agent.run(
            analysis=analysis,
            user_query=state.get("user_query"),
        )

        errors.extend(result.errors)
        warnings.extend(result.warnings)

        if result.search_summary.status == "success":
            node_status = "completed"
        elif result.search_summary.status == "partial":
            node_status = "completed_with_warnings"
        else:
            node_status = "failed"

        statuses, trace = _update_status(
            state=state,
            agent_key=search_agent.name,
            display_name=search_agent.display_name,
            description=search_agent.description,
            status=node_status,
            summary=result.summary,
        )

        return {
            "search_results": result.search_summary.model_dump(mode="json"),
            "search_completed": True,
            "errors": errors,
            "warnings": warnings,
            "agent_statuses": statuses,
            "agent_trace": trace,
        }

    return search_node


def make_doc_writer_node(
    doc_writer_agent: DocWriterAgent,
) -> Callable[[GraphState], dict[str, Any]]:
    """Create the LangGraph node function for Agent 3 (Doc Writer Agent)."""

    def doc_writer_node(state: GraphState) -> dict[str, Any]:
        raw_analysis = state.get("portfolio_analysis")
        raw_search = state.get("search_results")
        errors = list(state.get("errors") or [])
        warnings = list(state.get("warnings") or [])

        if not raw_analysis:
            msg = "Doc Writer Agent cannot generate a report without portfolio_analysis."
            errors.append(msg)
            statuses, trace = _update_status(
                state=state,
                agent_key=doc_writer_agent.name,
                display_name=doc_writer_agent.display_name,
                description=doc_writer_agent.description,
                status="failed",
                summary=msg,
            )
            return {
                "report": None,
                "report_content": "",
                "doc_writer_completed": True,
                "doc_writer_failed": True,
                "errors": errors,
                "warnings": warnings,
                "agent_statuses": statuses,
                "agent_trace": trace,
            }

        try:
            analysis = PortfolioAnalysis.model_validate(raw_analysis)
            search_summary = (
                SearchSummary.model_validate(raw_search) if raw_search else None
            )
            result = doc_writer_agent.run(
                analysis=analysis,
                search_summary=search_summary,
                user_query=state.get(
                    "user_query",
                    "Provide a comprehensive investment analysis of this portfolio.",
                ),
            )
        except Exception as exc:
            msg = f"Doc Writer Agent encountered an unexpected error: {exc}"
            errors.append(msg)
            statuses, trace = _update_status(
                state=state,
                agent_key=doc_writer_agent.name,
                display_name=doc_writer_agent.display_name,
                description=doc_writer_agent.description,
                status="failed",
                summary=msg,
            )
            return {
                "report": None,
                "report_content": "",
                "doc_writer_completed": True,
                "doc_writer_failed": True,
                "errors": errors,
                "warnings": warnings,
                "agent_statuses": statuses,
                "agent_trace": trace,
            }

        errors.extend(result.errors)
        warnings.extend(result.warnings)

        if result.success and result.report is not None:
            node_status = "completed_with_warnings" if result.warnings else "completed"
            statuses, trace = _update_status(
                state=state,
                agent_key=doc_writer_agent.name,
                display_name=doc_writer_agent.display_name,
                description=doc_writer_agent.description,
                status=node_status,
                summary=result.summary,
            )
            return {
                "report": result.report.model_dump(mode="json"),
                "report_content": result.report.markdown_content,
                "doc_writer_completed": True,
                "doc_writer_failed": False,
                "errors": errors,
                "warnings": warnings,
                "agent_statuses": statuses,
                "agent_trace": trace,
            }

        statuses, trace = _update_status(
            state=state,
            agent_key=doc_writer_agent.name,
            display_name=doc_writer_agent.display_name,
            description=doc_writer_agent.description,
            status="failed",
            summary=result.summary,
        )
        return {
            "report": None,
            "report_content": "",
            "doc_writer_completed": True,
            "doc_writer_failed": True,
            "errors": errors,
            "warnings": warnings,
            "agent_statuses": statuses,
            "agent_trace": trace,
        }

    return doc_writer_node
