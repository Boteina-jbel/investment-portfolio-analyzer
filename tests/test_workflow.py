"""Integration tests for the complete LangGraph multi-agent workflow."""

from __future__ import annotations

from pathlib import Path

from agents.doc_writer_agent import MANDATORY_SECTIONS
from config.settings import Settings
from graph.workflow import (
    build_portfolio_workflow,
    get_workflow_mermaid,
    run_portfolio_analysis,
)
from tests.conftest import FakeChatModel, FakeTavilyTool
from tools.tavily_search import TavilySearchClient


def test_complete_langgraph_workflow_execution(
    sample_portfolio_file: Path,
    test_settings: Settings,
) -> None:
    """Requirement 9: Executing the complete LangGraph workflow end-to-end."""
    fake_tavily = TavilySearchClient(tool=FakeTavilyTool(), settings=test_settings)
    fake_llm = FakeChatModel()

    final_state = run_portfolio_analysis(
        portfolio_path=str(sample_portfolio_file),
        user_query="Provide an educational investment portfolio analysis.",
        settings=test_settings,
        tavily_client=fake_tavily,
        llm=fake_llm,
    )

    assert final_state["execution_status"] == "completed"
    assert final_state["portfolio_completed"] is True
    assert final_state["search_completed"] is True
    assert final_state["doc_writer_completed"] is True
    assert final_state["portfolio_analysis"] is not None
    assert final_state["search_results"] is not None
    assert final_state["report"] is not None

    # Verify all four agents participated in execution trace
    agents_in_trace = [event["agent"] for event in final_state["agent_trace"]]
    assert "supervisor" in agents_in_trace
    assert "portfolio_agent" in agents_in_trace
    assert "search_agent" in agents_in_trace
    assert "doc_writer_agent" in agents_in_trace

    # Verify Supervisor orchestrated in proper sequence
    assert agents_in_trace[0] == "supervisor"
    assert agents_in_trace.index("portfolio_agent") < agents_in_trace.index("search_agent")
    assert agents_in_trace.index("search_agent") < agents_in_trace.index("doc_writer_agent")

    # Verify all 7 mandatory report sections exist in output
    report_md = final_state["report_content"]
    for num, title in MANDATORY_SECTIONS:
        assert f"## {num}. {title}" in report_md


def test_workflow_halts_when_portfolio_agent_fails(
    tmp_path: Path,
    test_settings: Settings,
) -> None:
    """Requirement 10: Supervisor halts workflow cleanly when Portfolio Agent fails."""
    invalid_file = tmp_path / "invalid.json"
    invalid_file.write_text('{"not": "a list"}', encoding="utf-8")

    fake_tavily = TavilySearchClient(tool=FakeTavilyTool(), settings=test_settings)
    fake_llm = FakeChatModel()

    final_state = run_portfolio_analysis(
        portfolio_path=str(invalid_file),
        settings=test_settings,
        tavily_client=fake_tavily,
        llm=fake_llm,
    )

    assert final_state["execution_status"] == "failed"
    assert final_state["portfolio_failed"] is True
    assert final_state["search_completed"] is False
    assert final_state["doc_writer_completed"] is False
    assert final_state["report_content"] == ""
    assert len(final_state["errors"]) >= 1
    assert final_state["agent_statuses"]["search_agent"]["status"] == "skipped"
    assert final_state["agent_statuses"]["doc_writer_agent"]["status"] == "skipped"
    assert fake_llm.invocations == 0


def test_workflow_handles_search_agent_failure_gracefully(
    sample_portfolio_file: Path,
    test_settings: Settings,
) -> None:
    """Requirement 10: Workflow degrades gracefully when Search Agent fails (no invented news)."""
    failing_tavily = TavilySearchClient(
        tool=FakeTavilyTool(fail_with=RuntimeError("Tavily API rate limit exceeded")),
        settings=test_settings,
    )
    fake_llm = FakeChatModel()

    final_state = run_portfolio_analysis(
        portfolio_path=str(sample_portfolio_file),
        settings=test_settings,
        tavily_client=failing_tavily,
        llm=fake_llm,
        abort_on_search_error=False,
    )

    assert final_state["execution_status"] == "completed_with_warnings"
    assert final_state["search_results"]["status"] == "failed"
    assert final_state["doc_writer_completed"] is True
    assert final_state["report"] is not None
    assert "No external market references were retrieved" in final_state["report_content"]


def test_workflow_aborts_on_search_error_when_strict_mode_enabled(
    sample_portfolio_file: Path,
    test_settings: Settings,
) -> None:
    """Supervisor stops before Doc Writer when abort_on_search_error=True and Search fails."""
    failing_tavily = TavilySearchClient(
        tool=FakeTavilyTool(fail_with=RuntimeError("Network unreachable")),
        settings=test_settings,
    )
    fake_llm = FakeChatModel()

    final_state = run_portfolio_analysis(
        portfolio_path=str(sample_portfolio_file),
        settings=test_settings,
        tavily_client=failing_tavily,
        llm=fake_llm,
        abort_on_search_error=True,
    )

    assert final_state["execution_status"] == "failed"
    assert final_state["doc_writer_completed"] is False
    assert final_state["agent_statuses"]["doc_writer_agent"]["status"] == "skipped"
    assert fake_llm.invocations == 0


def test_langgraph_mermaid_visualization_is_generated() -> None:
    """Compiled LangGraph exposes a valid Mermaid diagram containing all 4 agent nodes."""
    compiled = build_portfolio_workflow()
    mermaid = get_workflow_mermaid(compiled)

    assert isinstance(mermaid, str)
    assert "supervisor" in mermaid
    assert "portfolio_agent" in mermaid
    assert "search_agent" in mermaid
    assert "doc_writer_agent" in mermaid
