"""Unit tests for Agent 3 (Doc Writer Agent) and ReportService (Markdown & PDF export)."""

from __future__ import annotations

from pathlib import Path

from agents.doc_writer_agent import MANDATORY_SECTIONS, DocWriterAgent
from agents.portfolio_agent import ReadPortfolioAgent
from agents.search_agent import SearchAgent
from config.settings import Settings
from services.report_service import ReportService
from tests.conftest import FakeChatModel, FakeTavilyTool
from tools.tavily_search import TavilySearchClient


def test_doc_writer_generates_structured_seven_section_report_with_mock_llm(
    sample_portfolio_records: list[dict],
    test_settings: Settings,
) -> None:
    """Requirement 8: Generating a complete 7-section report using mocked LLM."""
    portfolio_res = ReadPortfolioAgent().run(portfolio_data=sample_portfolio_records)
    assert portfolio_res.analysis is not None

    search_client = TavilySearchClient(tool=FakeTavilyTool(), settings=test_settings)
    search_res = SearchAgent(tavily_client=search_client, settings=test_settings).run(
        portfolio_res.analysis
    )

    fake_llm = FakeChatModel()
    doc_agent = DocWriterAgent(llm=fake_llm, settings=test_settings)
    doc_res = doc_agent.run(
        analysis=portfolio_res.analysis,
        search_summary=search_res.search_summary,
    )

    assert doc_res.success is True
    assert doc_res.report is not None
    assert doc_res.report.generation_mode == "llm"
    assert fake_llm.invocations == 1
    assert len(doc_res.report.sections) == 7

    expected_titles = [title for _, title in MANDATORY_SECTIONS]
    actual_titles = [section.title for section in doc_res.report.sections]
    assert actual_titles == expected_titles

    # Verify Markdown includes all 7 numbered headings and clickable references
    md = doc_res.report.markdown_content
    for num, title in MANDATORY_SECTIONS:
        assert f"## {num}. {title}" in md
    assert "https://finance.example.com/" in md


def test_doc_writer_deterministic_fallback_and_pdf_export(
    sample_portfolio_records: list[dict],
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    """DocWriter falls back cleanly when LLM is unavailable and exports valid PDF & Markdown."""
    portfolio_res = ReadPortfolioAgent().run(portfolio_data=sample_portfolio_records)
    assert portfolio_res.analysis is not None

    search_client = TavilySearchClient(tool=FakeTavilyTool(), settings=test_settings)
    search_res = SearchAgent(tavily_client=search_client, settings=test_settings).run(
        portfolio_res.analysis
    )

    # No LLM and no GEMINI_API_KEY triggers grounded deterministic fallback
    doc_agent = DocWriterAgent(settings=test_settings)
    doc_res = doc_agent.run(
        analysis=portfolio_res.analysis,
        search_summary=search_res.search_summary,
    )

    assert doc_res.success is True
    assert doc_res.report is not None
    assert doc_res.report.generation_mode == "deterministic_fallback"
    assert len(doc_res.report.sections) == 7
    assert "Current market prices are unavailable" in doc_res.report.sections[3].content

    # Verify PDF and Markdown export
    report_service = ReportService()
    pdf_bytes = report_service.render_pdf(
        doc_res.report, portfolio_analysis=portfolio_res.analysis
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1500

    saved = report_service.save_report_files(
        doc_res.report,
        portfolio_analysis=portfolio_res.analysis,
        output_dir=tmp_path / "exports",
    )
    assert saved["markdown"].exists()
    assert saved["pdf"].exists()
    assert saved["pdf"].read_bytes().startswith(b"%PDF-")
