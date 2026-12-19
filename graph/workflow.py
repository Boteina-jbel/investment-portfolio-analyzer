"""LangGraph StateGraph construction, conditional routing, and execution helpers."""

from __future__ import annotations

from typing import Any, Iterator, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from agents.doc_writer_agent import DocWriterAgent
from agents.portfolio_agent import ReadPortfolioAgent
from agents.search_agent import SearchAgent
from agents.supervisor import SupervisorAgent
from config.settings import Settings, get_settings
from graph.nodes import (
    make_doc_writer_node,
    make_portfolio_node,
    make_search_node,
    make_supervisor_node,
)
from graph.state import GraphState, create_initial_state
from tools.tavily_search import TavilySearchClient


def route_from_supervisor(state: GraphState) -> str:
    """Conditional edge router driven by the Team Supervisor's decision."""
    target = state.get("next_agent", "FINISH")
    if target in ("portfolio_agent", "search_agent", "doc_writer_agent"):
        return target
    return END


def build_portfolio_workflow(
    settings: Optional[Settings] = None,
    supervisor_agent: Optional[SupervisorAgent] = None,
    portfolio_agent: Optional[ReadPortfolioAgent] = None,
    search_agent: Optional[SearchAgent] = None,
    doc_writer_agent: Optional[DocWriterAgent] = None,
    tavily_client: Optional[TavilySearchClient] = None,
    llm: Optional[BaseChatModel] = None,
):
    """Build and compile the LangGraph StateGraph coordinating all four agents.

    Topology:
        START -> supervisor
        supervisor --(conditional)--> portfolio_agent | search_agent | doc_writer_agent | END
        portfolio_agent -> supervisor
        search_agent -> supervisor
        doc_writer_agent -> supervisor
    """
    cfg = settings or get_settings()

    sup = supervisor_agent or SupervisorAgent()
    p_agent = portfolio_agent or ReadPortfolioAgent()
    s_agent = search_agent or SearchAgent(
        tavily_client=tavily_client,
        settings=cfg,
    )
    d_agent = doc_writer_agent or DocWriterAgent(
        llm=llm,
        settings=cfg,
    )

    builder = StateGraph(GraphState)

    # Register agent nodes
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


def get_workflow_mermaid(compiled_graph: Any = None) -> str:
    """Return the native LangGraph Mermaid diagram string for the workflow."""
    graph = compiled_graph or build_portfolio_workflow()
    return graph.get_graph().draw_mermaid()


def run_portfolio_analysis(
    portfolio_path: Optional[str] = None,
    portfolio_raw_json: Optional[str] = None,
    portfolio_data: Optional[list[dict[str, Any]]] = None,
    user_query: str = "Analyze my investment portfolio and generate a comprehensive report.",
    abort_on_search_error: bool = False,
    settings: Optional[Settings] = None,
    tavily_client: Optional[TavilySearchClient] = None,
    llm: Optional[BaseChatModel] = None,
) -> GraphState:
    """Invoke the compiled LangGraph multi-agent workflow synchronously."""
    compiled = build_portfolio_workflow(
        settings=settings,
        tavily_client=tavily_client,
        llm=llm,
    )
    initial_state = create_initial_state(
        user_query=user_query,
        portfolio_path=portfolio_path,
        portfolio_raw_json=portfolio_raw_json,
        portfolio_data=portfolio_data,
        abort_on_search_error=abort_on_search_error,
    )
    return compiled.invoke(initial_state)


def stream_portfolio_analysis(
    portfolio_path: Optional[str] = None,
    portfolio_raw_json: Optional[str] = None,
    portfolio_data: Optional[list[dict[str, Any]]] = None,
    user_query: str = "Analyze my investment portfolio and generate a comprehensive report.",
    abort_on_search_error: bool = False,
    settings: Optional[Settings] = None,
    tavily_client: Optional[TavilySearchClient] = None,
    llm: Optional[BaseChatModel] = None,
) -> Iterator[tuple[str, GraphState]]:
    """Stream intermediate node executions and merged GraphState for live UI updates.

    Yields:
        Tuples of ``(node_name, current_merged_state)`` after each LangGraph step.
    """
    compiled = build_portfolio_workflow(
        settings=settings,
        tavily_client=tavily_client,
        llm=llm,
    )
    current_state: dict[str, Any] = dict(
        create_initial_state(
            user_query=user_query,
            portfolio_path=portfolio_path,
            portfolio_raw_json=portfolio_raw_json,
            portfolio_data=portfolio_data,
            abort_on_search_error=abort_on_search_error,
        )
    )

    for event in compiled.stream(current_state, stream_mode="updates"):
        for node_name, state_delta in event.items():
            if isinstance(state_delta, dict):
                current_state.update(state_delta)
            yield node_name, current_state  # type: ignore[misc]
