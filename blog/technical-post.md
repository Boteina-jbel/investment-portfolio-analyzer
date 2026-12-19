---
title: "Building a Multi-Agent Investment Portfolio Analyzer with LangGraph, Tavily, Gemini & Streamlit"
published: false
description: "How I architected a fault-tolerant, zero-hallucination multi-agent financial portfolio analysis platform using LangGraph's hub-and-spoke StateGraph, deterministic Pydantic analytics, live Tavily research, and ReportLab PDF generation."
tags: ai, langgraph, python, streamlit
cover_image: ./images/cover.png
---

> **Educational Disclaimer:** This project was built strictly for educational financial analysis. It does not execute trades, does not guarantee investment outcomes, and does not provide personalized financial, legal, or tax advice.

---

## The Problem: Why Naive LLM Financial Tools Break Down

If you drop a JSON file of stock purchases into a single LLM prompt and ask *"Analyze my portfolio and give me a report"*, three predictable things go wrong almost immediately:

1. **Silent arithmetic hallucinations** — LLMs routinely miscalculate portfolio weights, forget to merge multiple purchase lots of the same ticker, or invent plausible-looking concentration metrics.
2. **Fabricated live market data & phantom citations** — When live prices or news aren't provided, a single prompt often hallucinates current share prices, makes up unrealized returns, or invents broken URLs in the references section.
3. **Brittle failure modes** — A malformed JSON row, a rate-limited search API, or a wrapped Markdown code block from an LLM crashes the entire pipeline instead of degrading gracefully.

To solve this properly, I designed and built the **AI-Powered Investment Portfolio Analyzer**—a structured, four-agent system orchestrated by **LangGraph** that enforces a strict separation between **deterministic financial math**, **live external web research**, and **LLM-powered narrative synthesis**.

In this post, I'll walk through the architecture, the typed state design, the six trickiest engineering challenges we ran into during development, and the final end-to-end implementation.

---

## System Architecture: Four Specialists in a Hub-and-Spoke Graph

Instead of chaining blind prompts together, the application models the workflow as a stateful **LangGraph `StateGraph`** using a **hub-and-spoke** topology. Every specialist agent reports back to a central **Team Supervisor**, which inspects preconditions, handles errors, and decides the next transition.

![LangGraph Hub-and-Spoke Multi-Agent Architecture](./images/architecture.png)
*Figure 1: Four-agent hub-and-spoke topology orchestrated by LangGraph's `StateGraph` with live streaming back to Streamlit.*

### Meet the Four Agents

| Agent | Module | Core Responsibility |
|---|---|---|
| **Agent 1: Read Portfolio Agent** | `agents/portfolio_agent.py` | Validates raw JSON via Pydantic, preserves field semantics, aggregates multi-lot positions, and computes deterministic allocations & HHI concentration metrics. |
| **Agent 2: Search Agent** | `agents/search_agent.py` | Builds targeted macroeconomic, sector, and asset queries from the *actual* portfolio weights and retrieves live news via LangChain's `TavilySearch` tool (`topic="finance"`). |
| **Agent 3: Doc Writer Agent** | `agents/doc_writer_agent.py` | Synthesizes a structured 7-section executive report using Google Gemini (`gemini-2.5-flash`), with deterministic Section 7 citations and an automatic grounded fallback. |
| **Agent 4: Team Supervisor** | `agents/supervisor.py` | Entry point and routing hub. Validates inter-agent dependencies, halts early on fatal input failures, caps orchestration loops, and tracks every decision for UI observability. |

### Technology Stack

- **Orchestration:** LangGraph (`StateGraph`, conditional edges, `stream_mode="updates"`)
- **LLM & Search:** LangChain, Google Gemini (`langchain-google-genai`), Tavily Search (`langchain-tavily`)
- **Validation & Config:** Pydantic v2 (`BaseModel`, field validators, `repr=False` secret masking)
- **Frontend & Charts:** Streamlit + Plotly interactive visualizations
- **Document Export:** ReportLab (executive PDF with styled tables & clickable URLs) + Markdown
- **Testing:** Pytest with dependency-injected offline mocks

---

## Designing the Shared `GraphState` and Typed Schemas

One of the highest-leverage decisions early in development was making every boundary between agents **strongly typed**. Rather than passing unstructured text blobs between prompts, each agent reads and writes validated Pydantic models serialized into a shared `GraphState` (`TypedDict`).

![Typed Data Models and GraphState Pipeline](./images/data_flow_schema.png)
*Figure 2: How raw historical purchase records flow through Pydantic models and accumulate inside LangGraph's shared `GraphState`.*

### Wiring the LangGraph Topology

In `graph/workflow.py`, the compiled graph enforces a clean control loop where **no specialist agent ever calls another specialist directly**:

```python
def route_from_supervisor(state: GraphState) -> str:
    """Conditional edge router driven by the Team Supervisor's decision."""
    target = state.get("next_agent", "FINISH")
    if target in ("portfolio_agent", "search_agent", "doc_writer_agent"):
        return target
    return END


def build_portfolio_workflow(
    settings: Optional[Settings] = None,
    tavily_client: Optional[TavilySearchClient] = None,
    llm: Optional[BaseChatModel] = None,
):
    builder = StateGraph(GraphState)

    builder.add_node("supervisor", make_supervisor_node(sup))
    builder.add_node("portfolio_agent", make_portfolio_node(p_agent))
    builder.add_node("search_agent", make_search_node(s_agent))
    builder.add_node("doc_writer_agent", make_doc_writer_node(d_agent))

    # Entry edge to Team Supervisor
    builder.add_edge(START, "supervisor")

    # Conditional routing managed by Team Supervisor
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "portfolio_agent": "portfolio_agent",
            "search_agent": "search_agent",
            "doc_writer_agent": "doc_writer_agent",
            END: END,
        },
    )

    # All specialist agents report back to Team Supervisor
    builder.add_edge("portfolio_agent", "supervisor")
    builder.add_edge("search_agent", "supervisor")
    builder.add_edge("doc_writer_agent", "supervisor")

    return builder.compile()
```

Inside `SupervisorAgent.decide()`, orchestration stays completely deterministic and auditable:
- **Loop circuit breaker:** Halts immediately if `iteration_count >= max_iterations` (default `10`).
- **Fatal upstream guard:** If `portfolio_failed` is `True`, the Supervisor skips both `search_agent` and `doc_writer_agent`, marks them `"skipped"` in `agent_statuses`, and routes directly to `END`.
- **Configurable search policy:** If `search_agent` fails (for example, network outage or missing Tavily key), the Supervisor either aborts (`abort_on_search_error=True`) or continues cleanly to `doc_writer_agent` with an explicit data-limitation disclosure.

---

## Six Technical Challenges (and How We Solved Them)

Building a demo that works on a happy path is easy. Making a financial multi-agent system trustworthy, resilient, and pleasant to use required solving six concrete engineering challenges.

![Zero-Hallucination and Fault-Tolerant Financial AI Guardrails](./images/guardrails_pipeline.png)
*Figure 3: The four guardrail layers ensuring deterministic accuracy, zero hallucinated citations, and graceful degradation.*

### Challenge 1: Preserving Input Semantics Without Mutating User Data

Real-world brokerage exports are messy. Suppose a user uploads a historical lot where `quantity * purchase_price` doesn't equal `total_invested` (because of stock splits, commissions, foreign exchange conversions, or lot-price conventions).

Should we silently overwrite `total_invested`? Reject the entire file?

Neither. In `services/portfolio_service.py`, we chose **semantic preservation with transparent observability**:
- `PortfolioItem` enforces strict structural validation (`symbol` normalized to uppercase, `quantity > 0`, `purchase_price > 0`, `total_invested > 0`, valid ISO `purchase_date`).
- `total_invested` is treated as the authoritative historical capital amount, while `purchase_price` is preserved *exactly as supplied* (never assumed to be split-adjusted per-share pricing).
- When `abs(round(quantity * purchase_price, 2) - total_invested)` exceeds both `$0.05` and `1%`, we emit a non-fatal `DataValidationNote` warning that flows into both the Streamlit UI and Section 4 of the generated report.
- Similarly, multiple purchase lots for the same ticker (e.g., two `NVDA` purchases on different dates) are detected, flagged with an informational note, and aggregated cleanly at the asset level.

### Challenge 2: Keeping LLMs Completely Out of Financial Math

LLMs are fantastic at synthesizing context, and notoriously unreliable at precision math. Every quantitative metric in this project is computed deterministically in `services/analysis_service.py` *before* Gemini ever sees the data:

- **Multi-lot asset aggregation** and **sector rollups** sorted by invested capital.
- **Herfindahl-Hirschman Index (HHI)** calculated on both asset and sector levels using **unrounded** percentage weights to avoid rounding drift:

```python
asset_weights_pct = [
    (a.total_invested / total_invested) * 100.0 for a in asset_allocations
]
asset_hhi = round(sum(w**2 for w in asset_weights_pct), 2)
```

- Standard HHI concentration classification (`< 1500` Unconcentrated, `1500–2500` Moderately Concentrated, `> 2500` Highly Concentrated).
- **Explicit honesty flags:** `PortfolioAnalysis` explicitly sets `current_market_prices_available = False` and attaches a `data_limitations` list so the downstream LLM is instructed—and structurally reminded—never to fabricate current market values, unrealized P/L, or percentage returns.

### Challenge 3: Eliminating Hallucinated Citations & Parsing LLM Output Reliably

Even with a strict system prompt, letting an LLM write a bibliography invites subtle URL mutations or invented publication dates.

Our fix in `agents/doc_writer_agent.py` splits report generation cleanly:
1. **Gemini generates Sections 1–6 + `key_findings` + `key_risks`** in a strict JSON object, grounded exclusively in the serialized `PortfolioAnalysis` and compact `SearchSummary` payloads.
2. **Section 7 (*References*) is assembled 100% deterministically in Python** from deduplicated `SearchResultItem` URLs returned by `SearchAgent`. An invented link is literally impossible.

We also hit two classic real-world LangChain/Gemini adapter quirks during integration:
- Newer `langchain-google-genai` responses can return `response.content` as a **list of structured content blocks** (`[{"text": "..."}]`) rather than a plain string.
- Models occasionally wrap raw JSON inside ` ```json ... ``` ` code fences even when asked not to.

`_generate_with_llm()` and `_parse_llm_json()` normalize both cases safely and verify that every mandatory key (`section_1` through `section_6`) is non-empty before accepting the payload.

### Challenge 4: Graceful Degradation When External APIs Fail

External APIs fail—keys expire, quotas run out, or a reviewer clones the repo without setting `.env` yet. We engineered resilience into both external integrations:

- **Tavily Search (`agents/search_agent.py` & `tools/tavily_search.py`):**
  - Prioritizes queries by portfolio weight (macro market query + top `max_sector_queries` sectors + top `max_asset_queries` holdings, enriched with a ticker-to-company hint dictionary like `NVDA -> NVIDIA`).
  - Normalizes varying LangChain response shapes (`dict`, `list`, or string error messages) and deduplicates results by URL.
  - **Fast-fail on auth errors:** If Tavily returns `401` / missing API key on query #1, the loop aborts immediately instead of wasting time failing 9 more times.
- **Gemini Doc Writer (`agents/doc_writer_agent.py`):**
  - If `GEMINI_API_KEY` is missing or the LLM call throws an error or returns malformed JSON, `DocWriterAgent` logs a warning and seamlessly switches to `_generate_deterministic_sections()`.
  - The user still receives a complete, factual 7-section Markdown + PDF report with tables, HHI analysis, risk observations, and verified references—and the UI transparently labels the generation mode (`Gemini LLM` vs `Deterministic Fallback`).

### Challenge 5: Live Multi-Agent Progress Streaming in Streamlit

Waiting 15–30 seconds on a frozen spinner makes a multi-agent workflow feel like a black box. Instead of calling `compiled.invoke()`, we built `stream_portfolio_analysis()` using LangGraph's `stream_mode="updates"`:

```python
for event in compiled.stream(current_state, stream_mode="updates"):
    for node_name, state_delta in event.items():
        if isinstance(state_delta, dict):
            current_state.update(state_delta)
        yield node_name, current_state
```

In `app.py`, each yielded update immediately redraws:
- Four side-by-side **Agent Progress Cards** (`Pending` → `Running` → `Completed` / `Completed (Warnings)` / `Failed` / `Skipped`).
- A chronological **Execution Trace** inside `st.status(...)` showing every Supervisor routing rationale and specialist result in real time.

### Challenge 6: Safe Markdown-to-ReportLab PDF Rendering

Generating an executive-grade PDF from LLM-authored Markdown with `ReportLab` has a notorious pitfall: ReportLab's `Paragraph` parses mini-XML markup. A single unescaped `&` (like *"Johnson & Johnson"* or *"S&P 500"*) or stray `<` crashes PDF rendering—yet naively escaping the entire string destroys Markdown links `[Title](https://...)` and `**bold**` formatting.

Our solution in `services/report_service.py` uses a two-pass placeholder strategy:

```python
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
```

By extracting and escaping Markdown links into safe tokens *first*, XML-escaping the remaining prose, converting bold markers, and then restoring the `<a href="...">` tags, the exported PDF preserves clickable blue underlined citations without ever choking on financial company names or URL query strings.

---

## Testing a Multi-Agent Workflow Offline

Testing multi-agent apps against live LLMs and search APIs is slow, flaky, and expensive. Because `build_portfolio_workflow()` accepts dependency-injected `tavily_client`, `llm`, and `settings` objects, our automated `pytest` suite covers the entire system offline across four dedicated test modules:

- `tests/test_portfolio_agent.py` — Valid JSON ingestion, malformed syntax, missing required fields, multi-lot aggregation, HHI calculations, and `purchase_price` semantics preservation.
- `tests/test_search_agent.py` — Query generation, URL deduplication, mocked Tavily responses, partial failures, and missing-key handling.
- `tests/test_doc_writer_agent.py` — Mocked Gemini JSON synthesis, deterministic fallback, verified Section 7 assembly, Markdown rendering, and ReportLab PDF byte validation.
- `tests/test_workflow.py` — End-to-end LangGraph routing, Supervisor decision logs, fatal early-exit on invalid portfolios, and `abort_on_search_error` propagation.

### Security Hygiene Note
API keys are loaded exclusively from `.env` via `config/settings.py` and marked with `Field(default=None, repr=False)` in the Pydantic `Settings` model—so secrets never leak into logs, tracebacks, or Streamlit debug output.

---

## Final Implementation & User Experience

The Streamlit dashboard (`app.py`) brings everything together into a clean three-tab workflow:

1. **Portfolio Upload & Multi-Agent Execution**
   - Upload any `.json` portfolio matching the 6-field schema (or click **Load Sample Portfolio**).
   - Instant Pydantic schema validation, preview dataframe, top-level KPI cards (Total Invested Capital, Unique Assets, Sectors Represented, Largest Asset Weight), and data-semantics notes.
   - Customizable focus query + live 4-agent execution tracker and Supervisor routing log.
2. **Analysis Results & Market Research**
   - Interactive **Plotly** asset allocation and sector exposure charts.
   - HHI concentration gauges, key findings, risk observations, and categorized Tavily market insights (Macro, Sector, Company) with clickable source links and dates.
3. **Generated Report & Downloads**
   - Full 7-section executive report rendered in-app with clickable references.
   - One-click **Download PDF Report** (ReportLab), **Download Markdown Report**, or save directly to `reports/`.

### Expected Input JSON Format

```json
[
  {
    "symbol": "NVDA",
    "sector": "Technology",
    "quantity": 15,
    "purchase_price": 88.50,
    "total_invested": 1327.50,
    "purchase_date": "2024-03-18"
  },
  {
    "symbol": "MSFT",
    "sector": "Technology",
    "quantity": 12,
    "purchase_price": 385.00,
    "total_invested": 4620.00,
    "purchase_date": "2024-01-22"
  }
]
```

### Quick Start

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configure API keys
cp .env.example .env
# Add TAVILY_API_KEY and GEMINI_API_KEY to .env

# 3. Launch the Streamlit app
streamlit run app.py
```

---

## Key Takeaways & What's Next

Building this project reinforced three core principles for production-minded AI engineering:

1. **Use deterministic code wherever determinism is possible.** Let Python calculate weights, HHI, and citation lists; let the LLM synthesize narrative and connect dots across research snippets.
2. **Design for partial failure from day one.** A hub-and-spoke `StateGraph` with explicit failure flags and grounded fallbacks turns brittle agent chains into resilient pipelines.
3. **Make orchestration visible.** Streaming `GraphState` deltas into live agent cards and decision logs builds user trust far better than a loading spinner ever could.

### Roadmap Ideas
- Integrate an authenticated live market pricing API for mark-to-market valuations, benchmark comparisons (e.g., S&P 500), and drawdown/Sharpe ratios.
- Add multi-currency FX normalization and CSV/Excel brokerage statement imports.
- Add LangGraph checkpoint persistence to compare portfolio concentration drift across historical snapshots.

---

*If you're building multi-agent workflows with LangGraph, I'd love to hear how you handle deterministic guardrails and offline testing in the comments!*
