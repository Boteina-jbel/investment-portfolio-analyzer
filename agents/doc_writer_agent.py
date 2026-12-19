"""Agent 3: Doc Writer Agent.

Synthesizes structured portfolio analytics and verified Tavily market research
into a comprehensive, seven-section investment analysis report using Gemini LLM,
with a strict deterministic fallback when LLM credentials are unavailable.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from config.settings import Settings, get_settings
from models.portfolio import PortfolioAnalysis
from models.report import (
    InvestmentReport,
    ReferenceItem,
    ReportSection,
    SearchSummary,
)
from services.llm_service import LLMConfigurationError, build_gemini_llm
from services.report_service import ReportService

logger = logging.getLogger(__name__)

MANDATORY_SECTIONS: list[tuple[int, str]] = [
    (1, "Introduction on Market Landscape"),
    (2, "Portfolio Overview"),
    (3, "Investment Strategy"),
    (4, "Performance Analysis"),
    (5, "Recommendations"),
    (6, "Conclusion"),
    (7, "References"),
]

EDUCATIONAL_DISCLAIMER = (
    "This report is generated for educational and informational financial analysis purposes only. "
    "It does not constitute personalized financial, legal, or tax advice, does not guarantee future "
    "investment performance, and does not execute or recommend immediate securities trades. "
    "Consult a qualified financial advisor before making investment decisions."
)

SYSTEM_PROMPT = """You are a senior institutional financial analyst writing an educational investment portfolio analysis report.

STRICT FACTUAL & COMPLIANCE RULES:
1. NEVER fabricate, estimate, or invent current share prices, current market values, unrealized gains/losses, percentage returns, dividend yields, P/E ratios, or news events that are not explicitly provided in the input data.
2. If current market prices are unavailable, explicitly state in Section 4 (Performance Analysis) that return and market-value performance calculations are limited by the available historical purchase data.
3. Clearly distinguish between:
   - Historical purchase information (provided in the user's JSON)
   - Calculated indicators (invested capital, allocation percentages, HHI concentration)
   - Current market information (from Tavily search results, if available)
   - AI-generated analytical interpretations
4. Preserve the provided purchase_price field semantics; do not assume purchase_price is a split-adjusted per-share price.
5. Never claim to execute trades or guarantee investment outcomes.
6. Only cite external sources provided in the search results. Do not invent URLs or publication dates.

OUTPUT FORMAT:
Return a valid JSON object ONLY (no markdown code fences around the JSON) with the following exact keys:
{
  "section_1": "Markdown content for 1. Introduction on Market Landscape",
  "section_2": "Markdown content for 2. Portfolio Overview",
  "section_3": "Markdown content for 3. Investment Strategy",
  "section_4": "Markdown content for 4. Performance Analysis",
  "section_5": "Markdown content for 5. Recommendations",
  "section_6": "Markdown content for 6. Conclusion",
  "key_findings": ["concise bullet 1", "concise bullet 2", "concise bullet 3"],
  "key_risks": ["concise risk 1", "concise risk 2", "concise risk 3"]
}
Note: Section 7 (References) will be assembled deterministically from verified retrieved sources to guarantee 100% accurate URLs.
"""


@dataclass
class DocWriterResult:
    """Structured output returned by DocWriterAgent."""

    success: bool
    report: Optional[InvestmentReport]
    errors: list[str]
    warnings: list[str]
    summary: str


class DocWriterAgent:
    """Specialized agent responsible for generating the seven-section analysis report."""

    name: str = "doc_writer_agent"
    display_name: str = "Doc Writer Agent"
    description: str = (
        "Synthesizes portfolio calculations and Tavily market research into a "
        "structured seven-section report formatted for Markdown and PDF export."
    )

    def __init__(
        self,
        llm: Optional[BaseChatModel] = None,
        settings: Optional[Settings] = None,
        report_service: Optional[ReportService] = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm = llm
        self._report_service = report_service or ReportService()

    def run(
        self,
        analysis: PortfolioAnalysis,
        search_summary: Optional[SearchSummary],
        user_query: str = "Provide a comprehensive analysis of my investment portfolio.",
    ) -> DocWriterResult:
        """Generate the structured seven-section InvestmentReport."""
        generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        warnings: list[str] = []
        errors: list[str] = []

        references = self._build_references(search_summary)
        references_md = self._format_references_markdown(references, search_summary)

        llm_client = self._resolve_llm(warnings)
        generation_mode = "deterministic_fallback"
        model_used: Optional[str] = None
        section_bodies: Optional[dict[int, str]] = None
        key_findings: list[str] = []
        key_risks: list[str] = []

        if llm_client is not None:
            try:
                parsed = self._generate_with_llm(
                    llm_client=llm_client,
                    analysis=analysis,
                    search_summary=search_summary,
                    user_query=user_query,
                )
                section_bodies = {
                    idx: str(parsed[f"section_{idx}"]).strip() for idx in range(1, 7)
                }
                key_findings = [
                    str(item).strip()
                    for item in parsed.get("key_findings", [])
                    if str(item).strip()
                ]
                key_risks = [
                    str(item).strip()
                    for item in parsed.get("key_risks", [])
                    if str(item).strip()
                ]
                generation_mode = "llm"
                model_used = getattr(llm_client, "model", None) or self._settings.gemini_model
            except Exception as exc:
                logger.warning("LLM report generation failed; falling back: %s", exc)
                warnings.append(
                    f"LLM report synthesis encountered an error ({exc}); "
                    "generated report using grounded deterministic fallback."
                )

        if section_bodies is None:
            section_bodies, key_findings, key_risks = self._generate_deterministic_sections(
                analysis=analysis,
                search_summary=search_summary,
            )

        section_bodies[7] = references_md

        sections = [
            ReportSection(number=num, title=title, content=section_bodies[num])
            for num, title in MANDATORY_SECTIONS
        ]

        report = InvestmentReport(
            title="Investment Portfolio Analysis Report",
            generated_at=generated_at,
            generation_mode=generation_mode,  # type: ignore[arg-type]
            model_used=model_used,
            disclaimer=EDUCATIONAL_DISCLAIMER,
            sections=sections,
            references=references,
            markdown_content="",
            key_findings=key_findings or self._default_findings(analysis),
            key_risks=key_risks or list(analysis.concentration.risk_observations),
        )
        report.markdown_content = self._report_service.render_markdown(report)

        mode_label = (
            f"Gemini LLM ({model_used})"
            if generation_mode == "llm"
            else "Deterministic Fallback (Grounded)"
        )
        summary = (
            f"Generated 7-section report via {mode_label} with "
            f"{len(references)} verified reference(s)."
        )

        return DocWriterResult(
            success=True,
            report=report,
            errors=errors,
            warnings=warnings,
            summary=summary,
        )

    def _resolve_llm(self, warnings: list[str]) -> Optional[BaseChatModel]:
        if self._llm is not None:
            return self._llm
        try:
            return build_gemini_llm(settings=self._settings)
        except LLMConfigurationError as exc:
            warnings.append(
                f"{exc} Generated report using grounded deterministic fallback."
            )
            return None
        except Exception as exc:
            warnings.append(
                f"Unable to initialize Gemini LLM ({exc}); using grounded deterministic fallback."
            )
            return None

    def _generate_with_llm(
        self,
        llm_client: BaseChatModel,
        analysis: PortfolioAnalysis,
        search_summary: Optional[SearchSummary],
        user_query: str,
    ) -> dict[str, Any]:
        """Invoke the LLM with structured portfolio & search context and parse JSON response."""
        prompt_payload = self._build_user_prompt(analysis, search_summary, user_query)
        response = llm_client.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=prompt_payload),
            ]
        )

        content = response.content
        if isinstance(content, list):
            # Handle multimodal/chunked content lists returned by newer LangChain adapters
            parts = []
            for block in content:
                if isinstance(block, dict) and "text" in block:
                    parts.append(str(block["text"]))
                else:
                    parts.append(str(block))
            raw_text = "\n".join(parts)
        else:
            raw_text = str(content)

        parsed = self._parse_llm_json(raw_text)
        for idx in range(1, 7):
            key = f"section_{idx}"
            if key not in parsed or not str(parsed[key]).strip():
                raise ValueError(f"LLM response missing required key '{key}'.")
        return parsed

    @staticmethod
    def _parse_llm_json(raw_text: str) -> dict[str, Any]:
        """Extract and parse a JSON object from LLM text, stripping optional fences."""
        cleaned = raw_text.strip()
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if fence_match:
            cleaned = fence_match.group(1).strip()
        else:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                cleaned = cleaned[start : end + 1]
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object from LLM.")
        return data

    @staticmethod
    def _build_user_prompt(
        analysis: PortfolioAnalysis,
        search_summary: Optional[SearchSummary],
        user_query: str,
    ) -> str:
        """Assemble grounded context payload for the Doc Writer LLM."""
        compact_search: dict[str, Any]
        if search_summary is None or not search_summary.results:
            compact_search = {
                "status": search_summary.status if search_summary else "unavailable",
                "note": (
                    "No live market search results were retrieved. Do NOT invent market news; "
                    "explicitly state that live external market research was unavailable."
                ),
                "errors": search_summary.errors if search_summary else [],
            }
        else:
            compact_search = {
                "status": search_summary.status,
                "retrieved_at": search_summary.retrieved_at,
                "total_results": search_summary.total_results,
                "market_insights": [
                    {
                        "title": r.title,
                        "url": r.url,
                        "published_date": r.published_date,
                        "snippet": r.snippet[:450],
                    }
                    for r in search_summary.market_insights[:5]
                ],
                "sector_insights": {
                    sector: [
                        {
                            "title": r.title,
                            "url": r.url,
                            "published_date": r.published_date,
                            "snippet": r.snippet[:350],
                        }
                        for r in items[:3]
                    ]
                    for sector, items in search_summary.sector_insights.items()
                },
                "asset_insights": {
                    symbol: [
                        {
                            "title": r.title,
                            "url": r.url,
                            "published_date": r.published_date,
                            "snippet": r.snippet[:350],
                        }
                        for r in items[:3]
                    ]
                    for symbol, items in search_summary.asset_insights.items()
                },
            }

        return (
            f"USER REQUEST:\n{user_query}\n\n"
            f"VERIFIED PORTFOLIO ANALYSIS (Historical Cost Basis & Deterministic Metrics):\n"
            f"{json.dumps(analysis.model_dump(), indent=2)}\n\n"
            f"VERIFIED TAVILY MARKET RESEARCH RESULTS:\n"
            f"{json.dumps(compact_search, indent=2)}\n\n"
            "Generate the JSON object containing sections 1 through 6, key_findings, and key_risks. "
            "Ensure every numerical figure matches the verified portfolio analysis above."
        )

    @staticmethod
    def _build_references(
        search_summary: Optional[SearchSummary],
    ) -> list[ReferenceItem]:
        if search_summary is None or not search_summary.results:
            return []
        refs: list[ReferenceItem] = []
        seen: set[str] = set()
        for item in search_summary.results:
            if item.url in seen:
                continue
            seen.add(item.url)
            refs.append(
                ReferenceItem(
                    title=item.title,
                    url=item.url,
                    published_date=item.published_date,
                    category=item.category,
                )
            )
        return refs

    @staticmethod
    def _format_references_markdown(
        references: list[ReferenceItem],
        search_summary: Optional[SearchSummary],
    ) -> str:
        if not references:
            reason = (
                "; ".join(search_summary.errors)
                if search_summary and search_summary.errors
                else "No external web sources were retrieved during this run."
            )
            return (
                "No external market references were retrieved for this report.\n\n"
                f"- **Search Status:** {search_summary.status if search_summary else 'unavailable'}\n"
                f"- **Details:** {reason}"
            )

        lines: list[str] = []
        for idx, ref in enumerate(references, start=1):
            date_suffix = f" — *Published: {ref.published_date}*" if ref.published_date else ""
            cat_suffix = f" ({ref.category.title()})" if ref.category else ""
            lines.append(f"{idx}. [{ref.title}]({ref.url}){cat_suffix}{date_suffix}")
        return "\n".join(lines)

    def _generate_deterministic_sections(
        self,
        analysis: PortfolioAnalysis,
        search_summary: Optional[SearchSummary],
    ) -> tuple[dict[int, str], list[str], list[str]]:
        """Generate grounded, factual sections 1..6 when LLM is unavailable."""
        conc = analysis.concentration

        # Section 1: Introduction on Market Landscape
        if search_summary and search_summary.results:
            market_bullets = []
            for item in search_summary.market_insights[:4]:
                date_tag = f" ({item.published_date})" if item.published_date else ""
                market_bullets.append(
                    f"- **{item.title}**{date_tag}: {item.snippet[:260].strip()} "
                    f"([Source]({item.url}))"
                )
            if not market_bullets:
                for item in search_summary.results[:3]:
                    date_tag = f" ({item.published_date})" if item.published_date else ""
                    market_bullets.append(
                        f"- **{item.title}**{date_tag}: {item.snippet[:260].strip()} "
                        f"([Source]({item.url}))"
                    )
            sec1 = (
                "### Current Market Research Highlights\n"
                f"Market context retrieved via Tavily Search on {search_summary.retrieved_at} "
                f"({search_summary.total_results} verified source(s) across market, sector, and asset queries):\n\n"
                + "\n".join(market_bullets)
                + "\n\n### Macroeconomic & Sector Relevance\n"
                f"The portfolio holds exposure across **{analysis.sector_count} sector(s)** "
                f"({', '.join(analysis.sectors)}). Investors should evaluate how macroeconomic "
                "developments—such as interest rate expectations, inflation dynamics, and sector earnings "
                "cycles referenced in the retrieved sources—affect both dominant and secondary holdings."
            )
        else:
            sec1 = (
                "### Market Landscape Availability Notice\n"
                "Live external market research via Tavily Search was not available during this execution. "
                "In accordance with factual reporting standards, no recent market news, macroeconomic "
                "statistics, or price movements have been fabricated.\n\n"
                "Configure a valid `TAVILY_API_KEY` in `.env` and re-run the workflow to populate this "
                "section with current market trends, economic developments, and sector news."
            )

        # Section 2: Portfolio Overview
        asset_table_lines = [
            "| Symbol | Sector | Quantity | Total Invested | Allocation (%) | Purchase Date(s) |",
            "|---|---|---:|---:|---:|---|",
        ]
        for asset in analysis.asset_allocations:
            asset_table_lines.append(
                f"| {asset.symbol} | {asset.sector} | {asset.total_quantity:g} | "
                f"${asset.total_invested:,.2f} | {asset.allocation_pct:.2f}% | "
                f"{', '.join(asset.purchase_dates)} |"
            )

        sector_table_lines = [
            "| Sector | Assets | Total Invested | Allocation (%) |",
            "|---|---|---:|---:|",
        ]
        for sector in analysis.sector_allocations:
            sector_table_lines.append(
                f"| {sector.sector} | {', '.join(sector.symbols)} | "
                f"${sector.total_invested:,.2f} | {sector.allocation_pct:.2f}% |"
            )

        sec2 = (
            "### Historical Portfolio Composition\n"
            f"- **Total Invested Capital (Historical Cost Basis):** ${analysis.total_invested_capital:,.2f}\n"
            f"- **Unique Assets:** {analysis.asset_count} ({', '.join(analysis.symbols)})\n"
            f"- **Recorded Positions / Lots:** {analysis.position_count}\n"
            f"- **Sectors Represented:** {analysis.sector_count} ({', '.join(analysis.sectors)})\n"
            f"- **Recorded Purchase Date Range:** {analysis.earliest_purchase_date} to {analysis.latest_purchase_date}\n\n"
            "### Asset Allocation Table\n"
            + "\n".join(asset_table_lines)
            + "\n\n### Sector Allocation Table\n"
            + "\n".join(sector_table_lines)
        )

        # Section 3: Investment Strategy
        sec3 = (
            "### Diversification & Capital Distribution\n"
            f"Based on calculated historical cost-basis indicators, capital is concentrated primarily in "
            f"**{conc.largest_sector_name}** ({conc.largest_sector_pct:.2f}% of total invested capital) "
            f"and led at the single-asset level by **{conc.largest_asset_symbol}** "
            f"({conc.largest_asset_pct:.2f}%).\n\n"
            f"- **Asset-Level Concentration (HHI):** {conc.asset_hhi:,.2f} — *{conc.asset_concentration_level}*\n"
            f"- **Sector-Level Concentration (HHI):** {conc.sector_hhi:,.2f} — *{conc.sector_concentration_level}*\n"
            f"- **Top-3 Assets Combined Weight:** {conc.top_3_assets_pct:.2f}%\n\n"
            "### Strategic Observations\n"
            "The portfolio exhibits an equity-focused allocation built through discrete historical purchases "
            f"spanning {analysis.earliest_purchase_date} through {analysis.latest_purchase_date}. "
            "Strategic alignment should be reviewed against the investor's personal time horizon, "
            "liquidity requirements, and risk tolerance."
        )

        # Section 4: Performance Analysis
        asset_research_lines: list[str] = []
        if search_summary and search_summary.asset_insights:
            asset_research_lines.append("### Qualitative Asset Context from Retrieved Research")
            for symbol, items in search_summary.asset_insights.items():
                top_item = items[0]
                date_tag = f" ({top_item.published_date})" if top_item.published_date else ""
                asset_research_lines.append(
                    f"- **{symbol}**: {top_item.title}{date_tag} — {top_item.snippet[:220].strip()}"
                )

        validation_notes_block = ""
        if analysis.validation_notes:
            note_lines = [f"- ({n.level.upper()}) {n.message}" for n in analysis.validation_notes]
            validation_notes_block = (
                "\n\n### Data Quality & Field Semantics Notes\n" + "\n".join(note_lines)
            )

        limitations_block = "\n".join(f"- {lim}" for lim in analysis.data_limitations)
        risk_block = "\n".join(f"- {obs}" for obs in conc.risk_observations)

        sec4 = (
            "### Data Scope & Performance Limitations\n"
            "**Important:** Current market prices are unavailable in the provided portfolio dataset. "
            "Consequently, current market value, unrealized profit/loss, total return percentages, and "
            "volatility/Sharpe metrics **cannot be computed** and have not been estimated.\n\n"
            "### Available Calculated Indicators (Cost Basis)\n"
            f"- **Total Capital Deployed:** ${analysis.total_invested_capital:,.2f}\n"
            f"- **Largest Single Position:** {conc.largest_asset_symbol} ({conc.largest_asset_pct:.2f}%)\n"
            f"- **Largest Sector Exposure:** {conc.largest_sector_name} ({conc.largest_sector_pct:.2f}%)\n"
            f"- **Asset HHI / Sector HHI:** {conc.asset_hhi:,.2f} / {conc.sector_hhi:,.2f}\n\n"
            "### Risk & Concentration Observations\n"
            f"{risk_block}\n\n"
            "### Explicit Data Limitations\n"
            f"{limitations_block}"
            + ("\n\n" + "\n".join(asset_research_lines) if asset_research_lines else "")
            + validation_notes_block
        )

        # Section 5: Recommendations
        recs: list[str] = []
        if conc.largest_asset_pct >= 25.0:
            recs.append(
                f"**Review Single-Asset Concentration ({conc.largest_asset_symbol} at {conc.largest_asset_pct:.2f}%):** "
                "Evaluate whether this position size aligns with maximum single-stock risk limits, "
                "and consider directing new capital toward underrepresented holdings."
            )
        if conc.largest_sector_pct >= 35.0:
            recs.append(
                f"**Balance Sector Exposure ({conc.largest_sector_name} at {conc.largest_sector_pct:.2f}%):** "
                "Assess exposure to sector-specific macro risks and evaluate complementary sectors "
                "to reduce correlation across holdings."
            )
        if analysis.asset_count < 8:
            recs.append(
                f"**Expand Portfolio Breadth (currently {analysis.asset_count} unique assets):** "
                "Consider whether adding diversified assets or broad-market funds fits long-term objectives."
            )
        recs.append(
            "**Track Live Market Valuations & Benchmarks:** Incorporate verified current market prices "
            "and a relevant benchmark index to enable accurate return, drawdown, and weight-drift tracking."
        )
        recs.append(
            "**Maintain Periodic Rebalancing Discipline:** Establish clear target allocation bands "
            "and review tax/transaction implications with a licensed financial professional before making changes."
        )
        sec5 = (
            "The following educational considerations are grounded strictly in the calculated "
            "portfolio structure and available market research:\n\n"
            + "\n".join(f"- {r}" for r in recs)
        )

        # Section 6: Conclusion
        sec6 = (
            f"This educational review analyzed a portfolio of **{analysis.asset_count} unique asset(s)** "
            f"spanning **{analysis.sector_count} sector(s)** with **${analysis.total_invested_capital:,.2f}** "
            "in recorded historical invested capital. "
            f"Concentration metrics indicate an asset-level HHI of **{conc.asset_hhi:,.2f}** "
            f"({conc.asset_concentration_level}) and a sector-level HHI of **{conc.sector_hhi:,.2f}** "
            f"({conc.sector_concentration_level}), anchored by **{conc.largest_asset_symbol}** "
            f"({conc.largest_asset_pct:.2f}%) and the **{conc.largest_sector_name}** sector "
            f"({conc.largest_sector_pct:.2f}%).\n\n"
            "Because current market prices are not included in the input JSON, quantitative return "
            "assessment remains limited to historical cost-basis allocation and risk-concentration "
            "indicators. Investors should combine these structural insights with up-to-date valuation "
            "data and professional financial guidance before taking action."
        )

        findings = self._default_findings(analysis)
        risks = list(conc.risk_observations)
        return {1: sec1, 2: sec2, 3: sec3, 4: sec4, 5: sec5, 6: sec6}, findings, risks

    @staticmethod
    def _default_findings(analysis: PortfolioAnalysis) -> list[str]:
        conc = analysis.concentration
        return [
            f"Total historical invested capital is ${analysis.total_invested_capital:,.2f} across {analysis.asset_count} unique assets and {analysis.sector_count} sectors.",
            f"Largest holding is {conc.largest_asset_symbol} at {conc.largest_asset_pct:.2f}% of invested capital; top 3 holdings represent {conc.top_3_assets_pct:.2f}%.",
            f"Primary sector exposure is {conc.largest_sector_name} ({conc.largest_sector_pct:.2f}%), with sector HHI of {conc.sector_hhi:,.2f} ({conc.sector_concentration_level}).",
            "Current market prices are not provided in the JSON; performance metrics are limited to historical cost-basis structure.",
        ]
