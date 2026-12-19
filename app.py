"""Streamlit User Interface for the AI-Powered Investment Portfolio Analyzer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import get_settings
from graph.state import create_initial_state
from graph.workflow import get_workflow_mermaid, stream_portfolio_analysis
from models.portfolio import PortfolioAnalysis
from models.report import InvestmentReport, SearchSummary
from services.analysis_service import AnalysisService
from services.portfolio_service import PortfolioService
from services.report_service import ReportService

st.set_page_config(
    page_title="AI-Powered Investment Portfolio Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #0F2942 0%, #1E3A5F 100%);
        padding: 1.5rem 1.75rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1rem;
    }
    .main-header h1 {
        color: #FFFFFF !important;
        margin: 0 0 0.35rem 0;
        font-size: 1.85rem;
        font-weight: 700;
    }
    .main-header p {
        color: #CBD5E1;
        margin: 0;
        font-size: 0.98rem;
    }
    .disclaimer-banner {
        background-color: #FEF3C7;
        border-left: 4px solid #D97706;
        color: #92400E;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        font-size: 0.88rem;
        margin-bottom: 1.15rem;
    }
    .kpi-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        text-align: left;
    }
    .kpi-label {
        color: #64748B;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        color: #0F2942;
        font-size: 1.55rem;
        font-weight: 700;
        margin-top: 0.25rem;
    }
    .kpi-sub {
        color: #64748B;
        font-size: 0.8rem;
        margin-top: 0.15rem;
    }
    .agent-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.95rem 1rem;
        min-height: 155px;
    }
    .agent-title {
        font-weight: 700;
        font-size: 1rem;
        color: #0F2942;
        margin-bottom: 0.35rem;
    }
    .agent-desc {
        color: #475569;
        font-size: 0.84rem;
        margin-bottom: 0.55rem;
    }
    .agent-result {
        color: #1E293B;
        font-size: 0.85rem;
        background-color: #F8FAFC;
        border-radius: 6px;
        padding: 0.5rem 0.65rem;
        border-left: 3px solid #1D4ED8;
    }
    .badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        margin-bottom: 0.45rem;
    }
    .badge-pending { background: #E2E8F0; color: #475569; }
    .badge-running { background: #DBEAFE; color: #1D4ED8; }
    .badge-completed { background: #DCFCE7; color: #166534; }
    .badge-completed_with_warnings { background: #FEF3C7; color: #92400E; }
    .badge-failed { background: #FEE2E2; color: #991B1B; }
    .badge-skipped { background: #F1F5F9; color: #64748B; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

CHART_PALETTE = [
    "#0F2942",
    "#1D4ED8",
    "#0EA5E9",
    "#10B981",
    "#F59E0B",
    "#6366F1",
    "#EF4444",
    "#64748B",
]


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "raw_portfolio_json": None,
        "portfolio_source_name": None,
        "preview_analysis": None,
        "preview_errors": [],
        "preview_notes": [],
        "preview_items": [],
        "workflow_state": None,
        "pdf_bytes": None,
        "saved_report_paths": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _status_badge_html(status: str) -> str:
    label_map = {
        "pending": "Pending",
        "running": "Running",
        "completed": "Completed",
        "completed_with_warnings": "Completed (Warnings)",
        "failed": "Failed",
        "skipped": "Skipped",
    }
    css_class = f"badge-{status}" if status in label_map else "badge-pending"
    label = label_map.get(status, status.title())
    return f'<span class="badge {css_class}">{label}</span>'


def _render_agent_cards(
    container: Any,
    agent_statuses: dict[str, dict[str, Any]],
) -> None:
    """Render the four agent progress cards inside a Streamlit placeholder."""
    ordered_keys = [
        "supervisor",
        "portfolio_agent",
        "search_agent",
        "doc_writer_agent",
    ]
    with container.container():
        cols = st.columns(4)
        for col, key in zip(cols, ordered_keys):
            info = agent_statuses.get(
                key,
                {
                    "display_name": key,
                    "description": "",
                    "status": "pending",
                    "summary": "Waiting to start.",
                },
            )
            with col:
                st.markdown(
                    f"""
                    <div class="agent-card">
                        <div class="agent-title">{info['display_name']}</div>
                        {_status_badge_html(info.get('status', 'pending'))}
                        <div class="agent-desc">{info.get('description', '')}</div>
                        <div class="agent-result">{info.get('summary', '')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def _validate_and_preview_portfolio(raw_json: str, source_name: str) -> None:
    """Validate uploaded/sample JSON immediately and cache preview metrics."""
    portfolio_service = PortfolioService()
    analysis_service = AnalysisService()
    load_result = portfolio_service.load_from_json_string(raw_json, source=source_name)

    st.session_state["raw_portfolio_json"] = raw_json
    st.session_state["portfolio_source_name"] = source_name
    st.session_state["preview_errors"] = load_result.errors
    st.session_state["preview_notes"] = [n.model_dump() for n in load_result.notes]

    if load_result.is_valid:
        analysis = analysis_service.analyze(
            load_result.items, validation_notes=load_result.notes
        )
        st.session_state["preview_items"] = [
            item.model_dump(mode="json") for item in load_result.items
        ]
        st.session_state["preview_analysis"] = analysis.model_dump(mode="json")
    else:
        st.session_state["preview_items"] = []
        st.session_state["preview_analysis"] = None


def _render_sidebar() -> None:
    settings = get_settings()
    with st.sidebar:
        st.markdown("### System Configuration")
        if settings.has_tavily_key:
            st.success("Tavily API Key: Configured")
        else:
            st.warning("Tavily API Key: Not Configured")

        if settings.has_gemini_key:
            st.success(f"Gemini API Key: Configured ({settings.gemini_model})")
        else:
            st.warning("Gemini API Key: Not Configured (Fallback Active)")

        st.caption(
            "API keys are loaded exclusively from environment variables (.env) "
            "and are never displayed in the UI or logs."
        )

        st.divider()
        st.markdown("### LangGraph Multi-Agent Team")
        st.markdown(
            """
            1. **Team Supervisor** — Orchestrates state transitions and routing.
            2. **Read Portfolio Agent** — Validates JSON & computes metrics.
            3. **Search Agent** — Fetches market/company news via Tavily.
            4. **Doc Writer Agent** — Generates the 7-section report.
            """
        )

        st.divider()
        st.info(
            "Educational Tool Only: Does not execute trades or provide guaranteed "
            "financial advice."
        )


def _render_dashboard_section(active_analysis: Optional[PortfolioAnalysis]) -> None:
    """Section A: Dashboard overview and top-level KPI metrics."""
    st.markdown(
        """
        <div class="main-header">
            <h1>AI-Powered Investment Portfolio Analyzer</h1>
            <p>Multi-Agent Financial Analysis &amp; Automated Reporting Platform powered by LangGraph, Tavily Search, and Gemini.</p>
        </div>
        <div class="disclaimer-banner">
            <strong>Educational Notice:</strong> This application performs educational portfolio analysis based on
            historical purchase data and public market research. It does not execute trades or offer guaranteed financial advice.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    if active_analysis is not None:
        total_cap = f"${active_analysis.total_invested_capital:,.2f}"
        asset_count = str(active_analysis.asset_count)
        sector_count = str(active_analysis.sector_count)
        top_holding = (
            f"{active_analysis.concentration.largest_asset_symbol} "
            f"({active_analysis.concentration.largest_asset_pct:.1f}%)"
        )
        pos_sub = f"{active_analysis.position_count} recorded lot(s)"
        sec_sub = f"Top: {active_analysis.concentration.largest_sector_name}"
        cap_sub = f"{active_analysis.earliest_purchase_date} to {active_analysis.latest_purchase_date}"
        conc_sub = active_analysis.concentration.asset_concentration_level
    else:
        total_cap = "—"
        asset_count = "0"
        sector_count = "0"
        top_holding = "—"
        pos_sub = "Upload a JSON portfolio"
        sec_sub = "No sectors loaded"
        cap_sub = "Historical cost basis"
        conc_sub = "Awaiting portfolio data"

    kpis = [
        (col1, "Total Invested Capital", total_cap, cap_sub),
        (col2, "Unique Assets", asset_count, pos_sub),
        (col3, "Sectors Represented", sector_count, sec_sub),
        (col4, "Largest Asset Weight", top_holding, conc_sub),
    ]
    for col, label, value, sub in kpis:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_upload_section() -> tuple[bool, str]:
    """Section B: Portfolio Upload, Validation, and Execution Trigger."""
    st.subheader("Portfolio Upload & Validation")
    settings = get_settings()

    upload_col, sample_col = st.columns([3, 1])
    with upload_col:
        uploaded_file = st.file_uploader(
            "Upload your investment portfolio JSON file",
            type=["json"],
            help="JSON array of objects with symbol, sector, quantity, purchase_price, total_invested, purchase_date.",
        )
    with sample_col:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        load_sample_clicked = st.button(
            "Load Sample Portfolio",
            width="stretch",
            help="Load data/sample_portfolio.json for a quick demonstration.",
        )

    if uploaded_file is not None:
        raw_text = uploaded_file.getvalue().decode("utf-8", errors="replace")
        if (
            raw_text != st.session_state.get("raw_portfolio_json")
            or uploaded_file.name != st.session_state.get("portfolio_source_name")
        ):
            _validate_and_preview_portfolio(raw_text, uploaded_file.name)
            st.session_state["workflow_state"] = None
            st.session_state["pdf_bytes"] = None
            st.session_state["saved_report_paths"] = None

    if load_sample_clicked:
        sample_path = Path(settings.sample_portfolio_path)
        if sample_path.exists():
            raw_sample = sample_path.read_text(encoding="utf-8")
            _validate_and_preview_portfolio(raw_sample, sample_path.name)
            st.session_state["workflow_state"] = None
            st.session_state["pdf_bytes"] = None
            st.session_state["saved_report_paths"] = None
        else:
            st.error(f"Sample portfolio file not found at {sample_path}.")

    # Display validation feedback & portfolio preview
    errors: list[str] = st.session_state.get("preview_errors") or []
    notes: list[dict[str, Any]] = st.session_state.get("preview_notes") or []
    items: list[dict[str, Any]] = st.session_state.get("preview_items") or []

    if errors:
        st.error("Portfolio validation failed. Please fix the issues below:")
        for err in errors:
            st.markdown(f"- {err}")

    if items:
        st.success(
            f"Valid portfolio loaded from `{st.session_state.get('portfolio_source_name')}` "
            f"({len(items)} record(s))."
        )
        df_preview = pd.DataFrame(items)
        st.dataframe(
            df_preview,
            width="stretch",
            hide_index=True,
            column_config={
                "symbol": st.column_config.TextColumn("Symbol"),
                "sector": st.column_config.TextColumn("Sector"),
                "quantity": st.column_config.NumberColumn("Quantity", format="%.4g"),
                "purchase_price": st.column_config.NumberColumn(
                    "Purchase Price (As Provided)", format="$%.2f"
                ),
                "total_invested": st.column_config.NumberColumn(
                    "Total Invested", format="$%.2f"
                ),
                "purchase_date": st.column_config.TextColumn("Purchase Date"),
            },
        )

        if notes:
            with st.expander(f"Data Validation & Semantics Notes ({len(notes)})"):
                for note in notes:
                    prefix = "Warning" if note.get("level") == "warning" else "Info"
                    st.markdown(f"- **{prefix}:** {note.get('message')}")

        with st.expander("View Raw JSON"):
            st.code(st.session_state["raw_portfolio_json"], language="json")

    user_query = st.text_input(
        "Analysis Focus / Request (optional)",
        value="Analyze my investment portfolio, assess concentration and sector risks, research current market developments, and generate a comprehensive report.",
    )

    can_run = bool(st.session_state.get("raw_portfolio_json")) and not errors
    run_clicked = st.button(
        "Run Multi-Agent Analysis",
        type="primary",
        disabled=not can_run,
        width="content",
    )
    return run_clicked, user_query


def _execute_workflow_with_live_progress(
    raw_json: str,
    source_name: str,
    user_query: str,
    cards_placeholder: Any,
    status_box: Any,
) -> dict[str, Any]:
    """Execute the compiled LangGraph workflow and update the UI after every node."""
    initial = create_initial_state(
        user_query=user_query,
        portfolio_path=source_name,
        portfolio_raw_json=raw_json,
    )
    _render_agent_cards(cards_placeholder, initial["agent_statuses"])

    final_state: dict[str, Any] = dict(initial)
    with status_box:
        with st.status("Executing LangGraph Multi-Agent Workflow...", expanded=True) as status:
            for node_name, current_state in stream_portfolio_analysis(
                portfolio_path=source_name,
                portfolio_raw_json=raw_json,
                user_query=user_query,
            ):
                final_state = dict(current_state)
                _render_agent_cards(cards_placeholder, final_state["agent_statuses"])
                latest_trace = (final_state.get("agent_trace") or [])[-1:]
                if latest_trace:
                    ev = latest_trace[0]
                    st.write(
                        f"**Step {ev['step']} — {ev['display_name']}** (`{ev['status']}`): {ev['message']}"
                    )

            exec_status = final_state.get("execution_status", "completed")
            if exec_status == "failed":
                status.update(label="Multi-Agent Workflow Failed", state="error")
            elif exec_status == "completed_with_warnings":
                status.update(
                    label="Multi-Agent Workflow Completed with Warnings",
                    state="complete",
                )
            else:
                status.update(label="Multi-Agent Workflow Completed", state="complete")

    return final_state


def _render_execution_section(workflow_state: Optional[dict[str, Any]]) -> Any:
    """Section C: Multi-Agent Execution Progress, Status Cards, and LangGraph Graph."""
    st.subheader("Multi-Agent Execution (LangGraph Orchestration)")
    cards_placeholder = st.empty()

    if workflow_state is not None:
        _render_agent_cards(cards_placeholder, workflow_state.get("agent_statuses", {}))
    else:
        default_state = create_initial_state()
        _render_agent_cards(cards_placeholder, default_state["agent_statuses"])

    if workflow_state is not None:
        warnings = workflow_state.get("warnings") or []
        errors = workflow_state.get("errors") or []
        if errors:
            with st.expander(f"Execution Errors ({len(errors)})", expanded=False):
                for err in errors:
                    st.error(err)
        if warnings:
            with st.expander(f"Execution Warnings & Notices ({len(warnings)})", expanded=False):
                for warn in warnings:
                    st.warning(warn)

        trace = workflow_state.get("agent_trace") or []
        decisions = workflow_state.get("supervisor_decisions") or []
        col_trace, col_graph = st.columns([3, 2])
        with col_trace:
            with st.expander("Agent Execution Trace & Supervisor Routing Log", expanded=True):
                if trace:
                    df_trace = pd.DataFrame(trace)[
                        ["step", "display_name", "status", "message", "timestamp"]
                    ]
                    st.dataframe(df_trace, width="stretch", hide_index=True)
                if decisions:
                    st.markdown("**Supervisor Routing Decisions:**")
                    for dec in decisions:
                        st.markdown(f"- {dec}")
        with col_graph:
            with st.expander("LangGraph StateGraph Topology (Mermaid)", expanded=True):
                mermaid_src = get_workflow_mermaid()
                st.code(mermaid_src, language="mermaid")
    else:
        with st.expander("LangGraph StateGraph Topology (Mermaid)", expanded=False):
            st.code(get_workflow_mermaid(), language="mermaid")

    return cards_placeholder


def _render_analysis_results_section(
    analysis: PortfolioAnalysis,
    search_summary: Optional[SearchSummary],
    report: Optional[InvestmentReport],
) -> None:
    """Section D: Charts, Tables, Concentration Risks, and Market Research Insights."""
    st.subheader("Portfolio & Market Analysis Results")

    # Charts Row
    chart_col1, chart_col2 = st.columns(2)

    df_assets = pd.DataFrame([a.model_dump() for a in analysis.asset_allocations])
    df_sectors = pd.DataFrame([s.model_dump() for s in analysis.sector_allocations])

    with chart_col1:
        st.markdown("#### Asset Distribution (Historical Cost Basis)")
        fig_assets = px.bar(
            df_assets.sort_values("total_invested", ascending=True),
            x="total_invested",
            y="symbol",
            orientation="h",
            color="sector",
            text=df_assets.sort_values("total_invested", ascending=True)[
                "allocation_pct"
            ].map(lambda v: f"{v:.1f}%"),
            color_discrete_sequence=CHART_PALETTE,
            labels={
                "total_invested": "Total Invested ($)",
                "symbol": "Asset",
                "sector": "Sector",
            },
        )
        fig_assets.update_layout(
            height=360,
            margin=dict(l=10, r=20, t=20, b=10),
            legend_title_text="Sector",
        )
        st.plotly_chart(fig_assets, width="stretch")

    with chart_col2:
        st.markdown("#### Sector Allocation")
        fig_sectors = px.pie(
            df_sectors,
            names="sector",
            values="total_invested",
            hole=0.48,
            color_discrete_sequence=CHART_PALETTE,
        )
        fig_sectors.update_traces(textinfo="label+percent", hovertemplate="%{label}: $%{value:,.2f} (%{percent})<extra></extra>")
        fig_sectors.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_sectors, width="stretch")

    # Tables Row
    tbl_col1, tbl_col2 = st.columns([3, 2])
    with tbl_col1:
        st.markdown("#### Asset Allocation Table")
        display_assets = df_assets[
            ["symbol", "sector", "total_quantity", "total_invested", "allocation_pct", "lot_count"]
        ].copy()
        st.dataframe(
            display_assets,
            width="stretch",
            hide_index=True,
            column_config={
                "symbol": "Symbol",
                "sector": "Sector",
                "total_quantity": st.column_config.NumberColumn("Quantity", format="%.4g"),
                "total_invested": st.column_config.NumberColumn("Total Invested", format="$%.2f"),
                "allocation_pct": st.column_config.NumberColumn("Weight (%)", format="%.2f%%"),
                "lot_count": "Lots",
            },
        )
    with tbl_col2:
        st.markdown("#### Sector Allocation Table")
        display_sectors = df_sectors[
            ["sector", "asset_count", "total_invested", "allocation_pct"]
        ].copy()
        st.dataframe(
            display_sectors,
            width="stretch",
            hide_index=True,
            column_config={
                "sector": "Sector",
                "asset_count": "Assets",
                "total_invested": st.column_config.NumberColumn("Total Invested", format="$%.2f"),
                "allocation_pct": st.column_config.NumberColumn("Weight (%)", format="%.2f%%"),
            },
        )

    # Concentration, Key Findings & Risks
    conc = analysis.concentration
    st.markdown("#### Concentration & Risk Indicators (Calculated)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Top-3 Assets Weight", f"{conc.top_3_assets_pct:.2f}%")
    m2.metric("Asset HHI (0-10,000)", f"{conc.asset_hhi:,.1f}", conc.asset_concentration_level)
    m3.metric("Sector HHI (0-10,000)", f"{conc.sector_hhi:,.1f}", conc.sector_concentration_level)
    m4.metric("Live Market Prices", "Unavailable", "Cost-Basis Analysis")

    find_col, risk_col = st.columns(2)
    with find_col:
        st.markdown("#### Main Findings")
        findings = report.key_findings if report else []
        if findings:
            for item in findings:
                st.markdown(f"- {item}")
        else:
            st.markdown(
                f"- Total invested capital: **${analysis.total_invested_capital:,.2f}** across "
                f"**{analysis.asset_count}** assets and **{analysis.sector_count}** sectors."
            )
    with risk_col:
        st.markdown("#### Important Risks & Limitations")
        risks = report.key_risks if report else conc.risk_observations
        for risk in risks:
            st.markdown(f"- {risk}")
        st.caption(
            "Note: Current market prices are not present in the input JSON; unrealized gains/losses "
            "and returns are intentionally not calculated."
        )

    # Market Research Insights
    st.markdown("#### Market Research Insights (Tavily Search Agent)")
    if search_summary is None:
        st.info("Run the multi-agent analysis to retrieve live market research insights.")
    elif not search_summary.results:
        st.warning(
            "No external market insights were retrieved. "
            + ("; ".join(search_summary.errors) if search_summary.errors else "")
        )
    else:
        st.caption(
            f"Retrieved {search_summary.total_results} unique source(s) across "
            f"{len(search_summary.queries_executed)} queries at {search_summary.retrieved_at}."
        )
        m_tab, s_tab, a_tab = st.tabs(["Market Landscape", "Sector Developments", "Asset News"])

        with m_tab:
            if search_summary.market_insights:
                for item in search_summary.market_insights:
                    date_str = f" | Published: {item.published_date}" if item.published_date else ""
                    st.markdown(f"**[{item.title}]({item.url})**{date_str}")
                    st.write(item.snippet[:350] + ("..." if len(item.snippet) > 350 else ""))
                    st.divider()
            else:
                st.info("No general market articles returned.")

        with s_tab:
            if search_summary.sector_insights:
                for sector_name, articles in search_summary.sector_insights.items():
                    st.markdown(f"##### {sector_name}")
                    for item in articles:
                        date_str = f" | Published: {item.published_date}" if item.published_date else ""
                        st.markdown(f"- **[{item.title}]({item.url})**{date_str}: {item.snippet[:260]}...")
            else:
                st.info("No sector-specific articles returned.")

        with a_tab:
            if search_summary.asset_insights:
                for symbol, articles in search_summary.asset_insights.items():
                    st.markdown(f"##### {symbol}")
                    for item in articles:
                        date_str = f" | Published: {item.published_date}" if item.published_date else ""
                        st.markdown(f"- **[{item.title}]({item.url})**{date_str}: {item.snippet[:260]}...")
            else:
                st.info("No asset-specific articles returned.")


def _render_report_section(
    report: InvestmentReport,
    analysis: PortfolioAnalysis,
) -> None:
    """Section E: Full 7-section report viewer with PDF and Markdown downloads."""
    report_service = ReportService()

    st.subheader("Generated Investment Analysis Report")
    mode_label = (
        f"Gemini LLM ({report.model_used})"
        if report.generation_mode == "llm"
        else "Grounded Deterministic Fallback"
    )
    st.caption(f"Generated: {report.generated_at} | Synthesis Mode: {mode_label}")

    if st.session_state.get("pdf_bytes") is None:
        st.session_state["pdf_bytes"] = report_service.render_pdf(
            report, portfolio_analysis=analysis
        )

    dl_col1, dl_col2, dl_col3 = st.columns([1, 1, 2])
    with dl_col1:
        st.download_button(
            label="Download PDF Report",
            data=st.session_state["pdf_bytes"],
            file_name="investment_portfolio_report.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            label="Download Markdown Report",
            data=report.markdown_content.encode("utf-8"),
            file_name="investment_portfolio_report.md",
            mime="text/markdown",
            width="stretch",
        )
    with dl_col3:
        if st.button("Save Copies to reports/ Folder", width="content"):
            saved = report_service.save_report_files(
                report,
                portfolio_analysis=analysis,
                output_dir=get_settings().reports_dir,
            )
            st.session_state["saved_report_paths"] = {
                k: str(v) for k, v in saved.items()
            }

    if st.session_state.get("saved_report_paths"):
        paths = st.session_state["saved_report_paths"]
        st.success(
            f"Saved reports to `{Path(paths['markdown']).name}` and `{Path(paths['pdf']).name}`."
        )

    st.divider()

    # Render all seven sections cleanly
    for section in sorted(report.sections, key=lambda s: s.number):
        st.markdown(f"### {section.number}. {section.title}")
        st.markdown(section.content)
        st.markdown("")

    # Explicit clickable reference list summary
    if report.references:
        with st.expander(f"Quick Reference Links ({len(report.references)})", expanded=False):
            for idx, ref in enumerate(report.references, start=1):
                date_part = f" ({ref.published_date})" if ref.published_date else ""
                st.markdown(f"{idx}. [{ref.title}]({ref.url}){date_part}")


def main() -> None:
    _init_session_state()
    _render_sidebar()

    workflow_state: Optional[dict[str, Any]] = st.session_state.get("workflow_state")

    # Determine active PortfolioAnalysis for Dashboard KPIs
    active_analysis: Optional[PortfolioAnalysis] = None
    if workflow_state and workflow_state.get("portfolio_analysis"):
        active_analysis = PortfolioAnalysis.model_validate(
            workflow_state["portfolio_analysis"]
        )
    elif st.session_state.get("preview_analysis"):
        active_analysis = PortfolioAnalysis.model_validate(
            st.session_state["preview_analysis"]
        )

    # Section A: Dashboard
    _render_dashboard_section(active_analysis)
    st.markdown("")

    # Tabs for clean navigation while keeping execution visible
    tab_upload, tab_results, tab_report = st.tabs(
        [
            "Portfolio Upload & Multi-Agent Execution",
            "Analysis Results & Market Research",
            "Generated Report & Downloads",
        ]
    )

    with tab_upload:
        # Section B: Portfolio Upload
        run_clicked, user_query = _render_upload_section()
        st.divider()

        # Section C: Multi-Agent Execution
        status_box = st.container()
        cards_placeholder = _render_execution_section(workflow_state)

        if run_clicked and st.session_state.get("raw_portfolio_json"):
            st.session_state["pdf_bytes"] = None
            st.session_state["saved_report_paths"] = None
            final_state = _execute_workflow_with_live_progress(
                raw_json=st.session_state["raw_portfolio_json"],
                source_name=st.session_state.get("portfolio_source_name") or "uploaded.json",
                user_query=user_query,
                cards_placeholder=cards_placeholder,
                status_box=status_box,
            )
            st.session_state["workflow_state"] = final_state
            st.rerun()

    with tab_results:
        if active_analysis is None:
            st.info("Upload a portfolio JSON file (or load the sample portfolio) to inspect analysis results.")
        else:
            search_summary = (
                SearchSummary.model_validate(workflow_state["search_results"])
                if workflow_state and workflow_state.get("search_results")
                else None
            )
            report_obj = (
                InvestmentReport.model_validate(workflow_state["report"])
                if workflow_state and workflow_state.get("report")
                else None
            )
            _render_analysis_results_section(active_analysis, search_summary, report_obj)

    with tab_report:
        if workflow_state and workflow_state.get("report") and active_analysis is not None:
            report_obj = InvestmentReport.model_validate(workflow_state["report"])
            _render_report_section(report_obj, active_analysis)
        else:
            st.info(
                "Run the multi-agent workflow from the 'Portfolio Upload & Multi-Agent Execution' "
                "tab to generate and download the seven-section investment report."
            )


if __name__ == "__main__":
    main()
