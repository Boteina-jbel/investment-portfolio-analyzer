"""Report formatting and export service (Markdown and ReportLab PDF)."""

from __future__ import annotations

import io
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from models.portfolio import PortfolioAnalysis
from models.report import InvestmentReport, ReferenceItem, ReportSection

# Corporate finance color palette
NAVY = colors.HexColor("#0F2942")
SLATE = colors.HexColor("#334155")
ACCENT = colors.HexColor("#1D4ED8")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER_GRAY = colors.HexColor("#CBD5E1")
WARN_BG = colors.HexColor("#FEF3C7")
WARN_TEXT = colors.HexColor("#92400E")
TEXT_DARK = colors.HexColor("#1E293B")
MUTED = colors.HexColor("#64748B")

MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def _inline_md_to_rl_xml(text: str) -> str:
    """Convert basic inline Markdown (**bold** and [text](url)) to ReportLab XML safely."""
    placeholders: list[tuple[str, str]] = []

    def _link_repl(match: re.Match[str]) -> str:
        label = escape(match.group(1))
        url = escape(match.group(2), {'"': "&quot;"})
        token = f"__RL_LINK_{len(placeholders)}__"
        placeholders.append(
            (token, f'<a href="{url}" color="#1D4ED8"><u>{label}</u></a>')
        )
        return token

    working = MARKDOWN_LINK_RE.sub(_link_repl, text)
    working = escape(working)
    working = BOLD_RE.sub(r"<b>\1</b>", working)

    for token, replacement in placeholders:
        working = working.replace(token, replacement)
    return working


class ReportService:
    """Renders InvestmentReport instances to Markdown and PDF and persists exports."""

    def render_markdown(self, report: InvestmentReport) -> str:
        """Assemble a clean, full Markdown document from a structured InvestmentReport."""
        lines: list[str] = [
            f"# {report.title}",
            "",
            f"*Generated (UTC): {report.generated_at}*",
            "",
            f"> **Educational Disclaimer:** {report.disclaimer}",
            "",
            "---",
            "",
        ]

        for section in sorted(report.sections, key=lambda s: s.number):
            heading = f"## {section.number}. {section.title}"
            lines.append(heading)
            lines.append("")
            lines.append(section.content.strip())
            lines.append("")

        return "\n".join(lines).strip() + "\n"

    def render_pdf(
        self,
        report: InvestmentReport,
        portfolio_analysis: Optional[PortfolioAnalysis] = None,
    ) -> bytes:
        """Generate a professionally styled PDF document using ReportLab."""
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=LETTER,
            leftMargin=0.75 * inch,
            rightMargin=0.75 * inch,
            topMargin=0.85 * inch,
            bottomMargin=0.8 * inch,
            title=report.title,
            author="AI-Powered Investment Portfolio Analyzer",
        )

        styles = self._build_styles()
        story: list = []

        # Title Banner Table
        banner_content = [
            [
                Paragraph(
                    f'<font color="#FFFFFF" size="16"><b>{escape(report.title)}</b></font><br/>'
                    f'<font color="#CBD5E1" size="9">Generated (UTC): {escape(report.generated_at)} | '
                    f'Mode: {escape(report.generation_mode.replace("_", " ").title())}</font>',
                    styles["BannerText"],
                )
            ]
        ]
        banner = Table(banner_content, colWidths=[doc.width])
        banner.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                    ("LEFTPADDING", (0, 0), (-1, -1), 14),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                    ("TOPPADDING", (0, 0), (-1, -1), 14),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
                ]
            )
        )
        story.append(banner)
        story.append(Spacer(1, 10))

        # Educational Disclaimer Box
        disclaimer_table = Table(
            [
                [
                    Paragraph(
                        f"<b>Educational Notice:</b> {escape(report.disclaimer)}",
                        styles["Disclaimer"],
                    )
                ]
            ],
            colWidths=[doc.width],
        )
        disclaimer_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#F59E0B")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ]
            )
        )
        story.append(disclaimer_table)
        story.append(Spacer(1, 12))

        # KPI Summary Strip
        if portfolio_analysis is not None:
            kpi_data = [
                [
                    Paragraph(
                        f'<font size="8" color="#64748B">TOTAL INVESTED CAPITAL</font><br/>'
                        f'<font size="13" color="#0F2942"><b>${portfolio_analysis.total_invested_capital:,.2f}</b></font>',
                        styles["KPICell"],
                    ),
                    Paragraph(
                        f'<font size="8" color="#64748B">UNIQUE ASSETS</font><br/>'
                        f'<font size="13" color="#0F2942"><b>{portfolio_analysis.asset_count}</b></font>',
                        styles["KPICell"],
                    ),
                    Paragraph(
                        f'<font size="8" color="#64748B">SECTORS</font><br/>'
                        f'<font size="13" color="#0F2942"><b>{portfolio_analysis.sector_count}</b></font>',
                        styles["KPICell"],
                    ),
                    Paragraph(
                        f'<font size="8" color="#64748B">TOP HOLDING</font><br/>'
                        f'<font size="13" color="#0F2942"><b>{escape(portfolio_analysis.concentration.largest_asset_symbol)} '
                        f'({portfolio_analysis.concentration.largest_asset_pct:.1f}%)</b></font>',
                        styles["KPICell"],
                    ),
                ]
            ]
            kpi_table = Table(kpi_data, colWidths=[doc.width / 4.0] * 4)
            kpi_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                        ("TOPPADDING", (0, 0), (-1, -1), 8),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ]
                )
            )
            story.append(kpi_table)
            story.append(Spacer(1, 14))

        # Report Sections 1..7
        for section in sorted(report.sections, key=lambda s: s.number):
            story.append(
                Paragraph(
                    f"{section.number}. {escape(section.title)}",
                    styles["SectionHeading"],
                )
            )
            story.append(
                HRFlowable(
                    width="100%",
                    thickness=0.8,
                    color=BORDER_GRAY,
                    spaceBefore=2,
                    spaceAfter=6,
                )
            )

            # For Section 2, embed structured Holdings & Sector Allocation tables before narrative
            if section.number == 2 and portfolio_analysis is not None:
                story.extend(self._build_portfolio_tables(portfolio_analysis, doc.width, styles))

            # For Section 7, render clickable references cleanly if references exist
            if section.number == 7 and report.references:
                story.extend(self._build_references_flowables(report.references, styles))
            else:
                story.extend(self._markdown_block_to_flowables(section.content, styles))

            story.append(Spacer(1, 10))

        def _draw_header_footer(canvas, doc_obj) -> None:
            canvas.saveState()
            canvas.setFont("Helvetica", 8)
            canvas.setFillColor(MUTED)
            canvas.drawString(
                doc_obj.leftMargin,
                LETTER[1] - 0.5 * inch,
                "AI-Powered Investment Portfolio Analyzer — Educational Report",
            )
            canvas.drawRightString(
                LETTER[0] - doc_obj.rightMargin,
                0.45 * inch,
                f"Page {doc_obj.page}",
            )
            canvas.drawString(
                doc_obj.leftMargin,
                0.45 * inch,
                "Not financial advice. Historical cost-basis analysis.",
            )
            canvas.restoreState()

        doc.build(story, onFirstPage=_draw_header_footer, onLaterPages=_draw_header_footer)
        return buffer.getvalue()

    def save_report_files(
        self,
        report: InvestmentReport,
        portfolio_analysis: Optional[PortfolioAnalysis] = None,
        output_dir: Optional[Path] = None,
        filename_prefix: str = "portfolio_report",
    ) -> dict[str, Path]:
        """Save both Markdown and PDF versions of the report to disk."""
        target_dir = output_dir or (Path(__file__).resolve().parent.parent / "reports")
        target_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        md_path = target_dir / f"{filename_prefix}_{timestamp}.md"
        pdf_path = target_dir / f"{filename_prefix}_{timestamp}.pdf"

        md_content = report.markdown_content or self.render_markdown(report)
        pdf_bytes = self.render_pdf(report, portfolio_analysis=portfolio_analysis)

        md_path.write_text(md_content, encoding="utf-8")
        pdf_path.write_bytes(pdf_bytes)

        return {"markdown": md_path, "pdf": pdf_path}

    @staticmethod
    def _build_styles() -> dict[str, ParagraphStyle]:
        base = getSampleStyleSheet()
        return {
            "BannerText": ParagraphStyle(
                "BannerText",
                parent=base["Normal"],
                leading=20,
                alignment=TA_LEFT,
            ),
            "Disclaimer": ParagraphStyle(
                "Disclaimer",
                parent=base["Normal"],
                fontSize=8.5,
                leading=12,
                textColor=WARN_TEXT,
            ),
            "KPICell": ParagraphStyle(
                "KPICell",
                parent=base["Normal"],
                alignment=TA_CENTER,
                leading=15,
            ),
            "SectionHeading": ParagraphStyle(
                "SectionHeading",
                parent=base["Heading2"],
                fontName="Helvetica-Bold",
                fontSize=13,
                leading=16,
                textColor=NAVY,
                spaceBefore=6,
                spaceAfter=2,
            ),
            "SubHeading": ParagraphStyle(
                "SubHeading",
                parent=base["Heading3"],
                fontName="Helvetica-Bold",
                fontSize=10.5,
                leading=14,
                textColor=SLATE,
                spaceBefore=6,
                spaceAfter=3,
            ),
            "Body": ParagraphStyle(
                "Body",
                parent=base["Normal"],
                fontName="Helvetica",
                fontSize=9.5,
                leading=13.5,
                textColor=TEXT_DARK,
                alignment=TA_JUSTIFY,
                spaceAfter=5,
            ),
            "Bullet": ParagraphStyle(
                "Bullet",
                parent=base["Normal"],
                fontName="Helvetica",
                fontSize=9.5,
                leading=13.5,
                textColor=TEXT_DARK,
                leftIndent=14,
                firstLineIndent=-8,
                spaceAfter=3,
            ),
            "TableHeader": ParagraphStyle(
                "TableHeader",
                parent=base["Normal"],
                fontName="Helvetica-Bold",
                fontSize=8.5,
                textColor=colors.white,
            ),
            "TableCell": ParagraphStyle(
                "TableCell",
                parent=base["Normal"],
                fontName="Helvetica",
                fontSize=8.5,
                textColor=TEXT_DARK,
            ),
            "Reference": ParagraphStyle(
                "Reference",
                parent=base["Normal"],
                fontName="Helvetica",
                fontSize=8.8,
                leading=12.5,
                textColor=TEXT_DARK,
                leftIndent=12,
                firstLineIndent=-12,
                spaceAfter=4,
            ),
        }

    def _build_portfolio_tables(
        self,
        analysis: PortfolioAnalysis,
        width: float,
        styles: dict[str, ParagraphStyle],
    ) -> list:
        """Build styled ReportLab tables for Asset Allocation and Sector Allocation."""
        flowables: list = []

        # Asset Allocation Table
        asset_rows = [
            [
                Paragraph("Symbol", styles["TableHeader"]),
                Paragraph("Sector", styles["TableHeader"]),
                Paragraph("Quantity", styles["TableHeader"]),
                Paragraph("Total Invested", styles["TableHeader"]),
                Paragraph("Weight (%)", styles["TableHeader"]),
                Paragraph("Purchase Date(s)", styles["TableHeader"]),
            ]
        ]
        for asset in analysis.asset_allocations:
            asset_rows.append(
                [
                    Paragraph(escape(asset.symbol), styles["TableCell"]),
                    Paragraph(escape(asset.sector), styles["TableCell"]),
                    Paragraph(f"{asset.total_quantity:g}", styles["TableCell"]),
                    Paragraph(f"${asset.total_invested:,.2f}", styles["TableCell"]),
                    Paragraph(f"{asset.allocation_pct:.2f}%", styles["TableCell"]),
                    Paragraph(escape(", ".join(asset.purchase_dates)), styles["TableCell"]),
                ]
            )

        asset_table = Table(
            asset_rows,
            colWidths=[
                width * 0.12,
                width * 0.24,
                width * 0.12,
                width * 0.18,
                width * 0.13,
                width * 0.21,
            ],
            repeatRows=1,
        )
        asset_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                    ("GRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        flowables.append(Paragraph("Asset Allocation Breakdown (Historical Cost Basis)", styles["SubHeading"]))
        flowables.append(asset_table)
        flowables.append(Spacer(1, 8))

        # Sector Allocation Table
        sector_rows = [
            [
                Paragraph("Sector", styles["TableHeader"]),
                Paragraph("Assets", styles["TableHeader"]),
                Paragraph("Total Invested", styles["TableHeader"]),
                Paragraph("Allocation (%)", styles["TableHeader"]),
            ]
        ]
        for sector in analysis.sector_allocations:
            sector_rows.append(
                [
                    Paragraph(escape(sector.sector), styles["TableCell"]),
                    Paragraph(escape(", ".join(sector.symbols)), styles["TableCell"]),
                    Paragraph(f"${sector.total_invested:,.2f}", styles["TableCell"]),
                    Paragraph(f"{sector.allocation_pct:.2f}%", styles["TableCell"]),
                ]
            )

        sector_table = Table(
            sector_rows,
            colWidths=[width * 0.30, width * 0.32, width * 0.20, width * 0.18],
            repeatRows=1,
        )
        sector_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), SLATE),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                    ("GRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        flowables.append(Paragraph("Sector Allocation Summary", styles["SubHeading"]))
        flowables.append(sector_table)
        flowables.append(Spacer(1, 8))

        return flowables

    def _build_references_flowables(
        self,
        references: list[ReferenceItem],
        styles: dict[str, ParagraphStyle],
    ) -> list:
        """Render clickable reference citations for Section 7."""
        flowables: list = []
        for idx, ref in enumerate(references, start=1):
            title_escaped = escape(ref.title)
            url_escaped = escape(ref.url, {'"': "&quot;"})
            date_part = f" ({escape(ref.published_date)})" if ref.published_date else ""
            cat_part = f" [{escape(ref.category.title())}]" if ref.category else ""
            html = (
                f'{idx}. <b>{title_escaped}</b>{date_part}{cat_part} — '
                f'<a href="{url_escaped}" color="#1D4ED8"><u>{escape(ref.url)}</u></a>'
            )
            flowables.append(Paragraph(html, styles["Reference"]))
        return flowables

    def _markdown_block_to_flowables(
        self,
        content: str,
        styles: dict[str, ParagraphStyle],
    ) -> list:
        """Convert Markdown text block into ReportLab Paragraphs."""
        flowables: list = []
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            # Skip markdown pipe tables in narrative since structured tables are rendered cleanly
            if line.startswith("|") and line.endswith("|"):
                continue
            if line.startswith("### "):
                flowables.append(
                    Paragraph(_inline_md_to_rl_xml(line[4:].strip()), styles["SubHeading"])
                )
            elif line.startswith("## "):
                flowables.append(
                    Paragraph(_inline_md_to_rl_xml(line[3:].strip()), styles["SubHeading"])
                )
            elif line.startswith("- ") or line.startswith("* "):
                bullet_text = _inline_md_to_rl_xml(line[2:].strip())
                flowables.append(Paragraph(f"&bull; {bullet_text}", styles["Bullet"]))
            else:
                flowables.append(Paragraph(_inline_md_to_rl_xml(line), styles["Body"]))
        return flowables
