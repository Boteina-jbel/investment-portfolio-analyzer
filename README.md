# AI-Powered Investment Portfolio Analyzer

![AI-Powered Investment Portfolio Analyzer Cover](blog/images/cover.png)

An educational, multi-agent financial portfolio analysis application built with **LangGraph**, **LangChain**, **Tavily Search**, **Google Gemini**, **Pydantic**, **ReportLab**, and **Streamlit**.

> **Educational Disclaimer:** This application is designed exclusively for educational financial analysis. It does **not** execute trades, does **not** guarantee investment performance, and does **not** provide personalized financial, legal, or tax advice.

> **Technical Deep Dive:** Read the full engineering walkthrough in [blog/technical-post.md](blog/technical-post.md).

---

## 1. Main Objectives

The **AI-Powered Investment Portfolio Analyzer** helps individual investors understand their historical investment portfolios by orchestrating four specialized AI agents to combine:

1. **Portfolio Data Analysis** — Schema validation, historical invested capital totals, asset/sector allocation breakdowns, and concentration metrics (HHI).
2. **Financial Market Research** — Live market, sector, and company-specific news retrieval via the Tavily Search API.
3. **Investment Performance & Risk Analysis** — Transparent distinction between historical purchase data, deterministic calculations, external market research, and AI interpretations without fabricating missing live market prices.
4. **Automated Report Generation** — Structured seven-section investment reports viewable in the UI and downloadable in both **PDF** and **Markdown** formats.

---

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| **Python 3.11+** | Core application language |
| **LangGraph** | Stateful multi-agent graph orchestration (`StateGraph`, conditional routing) |
| **LangChain** | Agent abstractions, LLM interface, and Tavily tool integration |
| **Tavily Search (`langchain-tavily`)** | Real-time financial web research with URL & publication date preservation |
| **Google Gemini (`langchain-google-genai`)** | Grounded report synthesis and financial reasoning |
| **Pydantic** | Strict portfolio & report data validation and settings management |
| **Streamlit & Plotly** | Interactive financial dashboard, live agent progress tracker, and charts |
| **ReportLab** | Executive-grade PDF report generation with tables and clickable links |
| **Pytest** | Offline automated unit and workflow integration testing |

---

## 3. Multi-Agent Architecture

The system implements exactly four specialized agents coordinated through a shared typed LangGraph `GraphState`:

![LangGraph Hub-and-Spoke Multi-Agent Architecture](blog/images/architecture.png)

<details>
<summary>View interactive Mermaid diagram</summary>

```mermaid
flowchart TD
    User["User / Streamlit UI<br/>(Uploads Portfolio JSON + Query)"] --> Start((START))
    Start --> Supervisor["Agent 4: Team Supervisor<br/>(Central LangGraph Coordinator)"]

    Supervisor -->|"1. Portfolio not analyzed"| PortfolioAgent["Agent 1: Read Portfolio Agent<br/>(JSON Validation + Financial Metrics)"]
    PortfolioAgent -->|"Updates portfolio_data & portfolio_analysis"| Supervisor

    Supervisor -->|"2. Portfolio valid & search pending"| SearchAgent["Agent 2: Search Agent<br/>(LangChain Tavily Search Tool)"]
    SearchAgent -->|"Updates search_results (URLs & dates)"| Supervisor

    Supervisor -->|"3. Research collected & report pending"| DocWriter["Agent 3: Doc Writer Agent<br/>(Gemini LLM / Grounded Fallback)"]
    DocWriter -->|"Updates 7-section report & Markdown"| Supervisor

    Supervisor -->|"4. Completed OR Fatal Error"| End((END))
    End --> Output["Streamlit Results Dashboard<br/>(Charts, Report Viewer, PDF & MD Export)"]
```

</details>

### Description of Each Agent

1. **Agent 1 — Read Portfolio Agent (`agents/portfolio_agent.py`)**
   - Reads and validates the uploaded JSON portfolio via `PortfolioService` (`Pydantic`).
   - Detects invalid JSON syntax, missing required fields (`symbol`, `sector`, `quantity`, `purchase_price`, `total_invested`, `purchase_date`), and invalid values.
   - Preserves original `purchase_price` field semantics without assuming split-adjusted per-share pricing, and flags arithmetic discrepancies (`quantity * purchase_price` vs `total_invested`) as transparent validation notes.
   - Aggregates multi-lot holdings by symbol and computes deterministic metrics via `AnalysisService`: total invested capital, asset/sector allocations, top-3 weight, and Herfindahl-Hirschman Index (HHI) concentration scores.

2. **Agent 2 — Search Agent (`agents/search_agent.py`)**
   - Integrates the real LangChain `TavilySearch` tool (`tools/tavily_search.py`).
   - Dynamically constructs targeted queries based on the actual holdings and sectors in the portfolio (macroeconomic landscape, top sectors, and top companies).
   - Preserves source titles, clickable URLs, snippets, relevance scores, and publication dates when provided by Tavily.
   - Deduplicates URLs and handles missing API keys or API outages gracefully without fabricating market news.

3. **Agent 3 — Doc Writer Agent (`agents/doc_writer_agent.py`)**
   - Consumes the verified `PortfolioAnalysis` and `SearchSummary` from shared state.
   - Uses Google Gemini (`ChatGoogleGenerativeAI`) with strict factual grounding rules (and a deterministic grounded fallback if `GEMINI_API_KEY` is unavailable) to generate all **seven mandatory report sections**:
     1. *Introduction on Market Landscape*
     2. *Portfolio Overview*
     3. *Investment Strategy*
     4. *Performance Analysis*
     5. *Recommendations*
     6. *Conclusion*
     7. *References*
   - Assembles Section 7 (*References*) deterministically from verified Search Agent URLs so hallucinated citations cannot occur.
   - Explicitly discloses when current market prices are unavailable rather than fabricating returns.

4. **Agent 4 — Team Supervisor (`agents/supervisor.py`)**
   - Entry point and central hub of the LangGraph `StateGraph`.
   - Evaluates shared state after every node transition, enforces data dependencies, routes execution via conditional edges (`route_from_supervisor`), halts early if portfolio validation fails, handles downstream errors, and tracks full routing decisions for UI visibility.

---

## 4. LangGraph Workflow, Data Schemas & Guardrails

Implemented in `graph/state.py`, `graph/nodes.py`, and `graph/workflow.py`:

- **Typed Shared State (`GraphState`)**: Carries `user_query`, `portfolio_path`, `portfolio_raw_json`, `portfolio_data`, `portfolio_analysis`, `search_results`, `report`, `report_content`, `execution_status`, `errors`, `warnings`, `agent_statuses`, `agent_trace`, and `supervisor_decisions`.
- **Conditional Routing**: Every specialist node (`portfolio_agent`, `search_agent`, `doc_writer_agent`) returns control to `supervisor`. The Supervisor inspects completion and error flags to determine whether to dispatch the next specialist agent or terminate at `END`.
- **Live Streaming & Visualization**: `stream_portfolio_analysis()` streams state deltas after each node so the Streamlit UI updates agent progress cards live. `get_workflow_mermaid()` exposes the native LangGraph Mermaid graph definition via `compiled_graph.get_graph().draw_mermaid()`.

### Typed Data Models & State Flow

![Typed Data Models and GraphState Pipeline](blog/images/data_flow_schema.png)

### Zero-Hallucination & Resilience Guardrails

![Zero-Hallucination and Fault-Tolerant Financial AI Guardrails](blog/images/guardrails_pipeline.png)

---

## 5. Project Structure

```text
investment-portfolio-analyzer/
├── app.py                        # Streamlit user interface
├── agents/
│   ├── __init__.py
│   ├── portfolio_agent.py        # Agent 1: Read Portfolio Agent
│   ├── search_agent.py           # Agent 2: Search Agent (Tavily)
│   ├── doc_writer_agent.py       # Agent 3: Doc Writer Agent (Gemini + fallback)
│   └── supervisor.py             # Agent 4: Team Supervisor
├── graph/
│   ├── __init__.py
│   ├── state.py                  # Typed GraphState definition
│   ├── nodes.py                  # LangGraph node wrappers
│   └── workflow.py               # StateGraph wiring, conditional edges & streaming
├── tools/
│   ├── __init__.py
│   └── tavily_search.py          # LangChain TavilySearch tool wrapper
├── models/
│   ├── __init__.py
│   ├── portfolio.py              # Portfolio & financial metrics Pydantic models
│   └── report.py                 # Search & 7-section report Pydantic models
├── services/
│   ├── __init__.py
│   ├── portfolio_service.py      # JSON ingestion & validation
│   ├── analysis_service.py       # Deterministic financial calculations
│   ├── llm_service.py            # Gemini LLM client factory
│   └── report_service.py         # Markdown renderer & ReportLab PDF exporter
├── config/
│   ├── __init__.py
│   └── settings.py               # Environment variable configuration
├── blog/
│   ├── technical-post.md         # Dev.to technical blog post
│   └── images/
│       ├── cover.png             # Project & blog hero cover image
│       ├── architecture.png      # LangGraph hub-and-spoke architecture diagram
│       ├── data_flow_schema.png  # Typed Pydantic & GraphState pipeline diagram
│       └── guardrails_pipeline.png # Anti-hallucination & resilience guardrails diagram
├── data/
│   ├── sample_portfolio.json     # Multi-sector sample portfolio for demonstration
│   └── test_portfolio.json       # Multi-lot test portfolio across 6 sectors
├── reports/                      # Exported PDF and Markdown reports
├── tests/
│   ├── conftest.py               # Offline fixtures & mocks
│   ├── test_portfolio_agent.py
│   ├── test_search_agent.py
│   ├── test_doc_writer_agent.py
│   └── test_workflow.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 6. Installation Instructions

1. **Clone or open the repository:**
   ```bash
   cd investment-portfolio-analyzer
   ```

2. **Create and activate a Python 3.11+ virtual environment:**

   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 7. Environment Configuration

API keys are loaded exclusively from environment variables via `.env` and are never hardcoded or exposed in logs or the UI.

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Add your API keys to `.env`:
   ```env
   TAVILY_API_KEY=your_tavily_api_key_here
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   TAVILY_MAX_RESULTS=4
   ```

- **Tavily API Key**: Required for live financial web research via the Search Agent. If omitted, the Search Agent records a clear warning and skips external sources without fabricating news.
- **Gemini API Key**: Required for LLM-synthesized narrative reports via the Doc Writer Agent. If omitted, the Doc Writer Agent automatically uses a grounded deterministic report generator so the workflow remains demonstrable.

---

## 8. How to Run and Use the Application

1. **Launch Streamlit:**
   ```bash
   streamlit run app.py
   ```
2. **Upload a Portfolio:**
   - Open the **Portfolio Upload & Multi-Agent Execution** tab.
   - Upload your `.json` portfolio file or click **Load Sample Portfolio** (`data/sample_portfolio.json`).
   - Review the instant schema validation table and any data-quality notes.
3. **Execute the Multi-Agent Analysis:**
   - Optionally customize the analysis focus query.
   - Click **Run Multi-Agent Analysis** and watch the **Team Supervisor**, **Read Portfolio Agent**, **Search Agent**, and **Doc Writer Agent** cards update live.
4. **Explore Analysis Results:**
   - Switch to **Analysis Results & Market Research** to inspect Plotly asset/sector charts, HHI concentration indicators, main findings, key risks, and categorized Tavily market insights.
5. **Generate and Download Reports:**
   - Switch to **Generated Report & Downloads** to view the complete 7-section report with clickable references.
   - Click **Download PDF Report** (ReportLab), **Download Markdown Report**, or **Save Copies to reports/ Folder**.

### Expected Input JSON Format

```json
[
  {
    "symbol": "AAPL",
    "sector": "Technology",
    "quantity": 13,
    "purchase_price": 1202.57,
    "total_invested": 15633.41,
    "purchase_date": "2022-03-12"
  },
  {
    "symbol": "MSFT",
    "sector": "Technology",
    "quantity": 5,
    "purchase_price": 310.50,
    "total_invested": 1552.50,
    "purchase_date": "2023-01-15"
  }
]
```

---

## 9. Running Automated Tests

All automated tests run completely offline using mocks for Tavily and LLM calls—no paid API keys are required.

```bash
pytest -v
```

Covered scenarios include:
- Valid JSON portfolio reading and schema validation
- Malformed JSON and missing file handling
- Missing required field detection
- Total invested capital, multi-lot aggregation, and `purchase_price` semantics preservation
- Sector allocation and HHI concentration calculations
- Search Agent execution with mocked Tavily responses
- Tavily API failures and missing key handling
- 7-section report generation (mocked LLM + deterministic fallback) and ReportLab PDF/Markdown export
- Full end-to-end LangGraph workflow execution
- Inter-agent failure propagation (halting on invalid portfolio, graceful degradation vs strict abort on search failure)

---

## 10. Limitations & Future Improvements

### Current Limitations
- **No Live Market Pricing Feed:** Because the input JSON contains historical purchase records only, current market valuations, unrealized profit/loss, and time-weighted returns are intentionally not calculated.
- **Historical Cost-Basis Weights:** Allocation percentages and HHI concentration reflect historical invested capital rather than live mark-to-market weights.
- **No Transaction/Cash Accounting:** Dividends, brokerage commissions, taxes, and cash balances are outside the current JSON schema.

### Future Improvements
- Integrate an authenticated market data API (e.g., official exchange or financial data provider) to compute live mark-to-market valuations, benchmark comparisons (e.g., S&P 500), and drawdown/Sharpe metrics.
- Add multi-currency support and FX conversion tracking.
- Support CSV/Excel brokerage statement imports alongside JSON.
- Add LangGraph checkpoint persistence to compare portfolio snapshots over time.
