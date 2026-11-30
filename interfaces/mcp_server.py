"""
MCP server: exposes the research assistant as open, standard tools that any MCP client
(Claude Desktop, Claude Code, IDEs, other agents) can call.

Tools
  ask_research_question   full guarded multi-agent pipeline (papers + graph + data + charts)
  search_papers           retrieval only: matching papers and excerpts, no generation
  explore_knowledge_graph relationships between concepts across the literature
  list_datasets           tables and columns available to SQL
  run_readonly_sql        validated, read-only SQL over the research tables
  plot_numbers            chart numbers given inline; returns the PNG

Run:
    python -m interfaces.mcp_server                     # stdio (for Claude Desktop / Code)
    python -m interfaces.mcp_server --http              # streamable HTTP on MCP_HOST:MCP_PORT/mcp
"""
from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

import anyio
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from config.settings import settings

# stdio transport: stdout belongs to the protocol, so all logs go to stderr.
logging.basicConfig(level=settings.log_level, stream=sys.stderr)
logger = logging.getLogger(__name__)

mcp = MCPServer(
    "food-protein-research",
    instructions=(
        "Research assistant for plant and animal protein and food-functionality research. "
        "Use ask_research_question for questions that need an answer with citations; "
        "search_papers to find literature; explore_knowledge_graph for relationships "
        "(e.g. which processes affect which functional properties); list_datasets and "
        "run_readonly_sql for numeric data; plot_numbers to chart numbers you already have."
    ),
)


def _guard(text: str) -> None:
    """Apply guardrail layer 1 to free-text tool inputs (tools are called by other agents too)."""
    if not settings.guardrails_enabled:
        return
    from guardrails.input_guard import check_input, refusal_message

    decision = check_input(text)
    if not decision.allowed:
        raise ToolError(refusal_message(decision))


def _compact_papers(papers: list[dict] | None) -> list[dict]:
    keys = ("title", "authors", "year", "journal", "doi", "url", "relevance", "matched_sections")
    return [{k: p.get(k) for k in keys if p.get(k) not in (None, "", [])} for p in papers or []]


@mcp.tool()
async def ask_research_question(question: str, thread_id: str = "mcp") -> dict[str, Any]:
    """Answer a research question with the full multi-agent pipeline (guardrails, papers,
    knowledge graph, SQL over data tables, charts). Returns the answer with numbered
    citations, the sources behind them, matching papers and guardrail results.
    Reuse the same thread_id for follow-up questions."""
    from graph.orchestrator import ask

    result = await anyio.to_thread.run_sync(ask, question, thread_id)
    out_guard = (result.get("guardrails") or {}).get("output") or {}
    return {
        "answer": result.get("answer"),
        "agents": result.get("sectors"),
        "interpreted_question": result.get("standalone_question"),
        "sources": [{k: s.get(k) for k in ("n", "title", "year", "section", "doi", "url")} for s in result.get("sources") or []],
        "papers": _compact_papers(result.get("papers")),
        "sql": result.get("sql"),
        "table_preview": (result.get("table_preview") or [])[:20],
        "chart_file": (result.get("plot") or {}).get("file_path"),
        "graph_findings": result.get("findings"),
        "guardrail_verdict": out_guard.get("verdict"),
        "guardrail_warnings": out_guard.get("warnings", []),
        "blocked": bool(result.get("blocked")),
        "from_cache": result.get("from_cache"),
    }


@mcp.tool()
async def search_papers(query: str, max_papers: int = 5, excerpts: int = 5) -> dict[str, Any]:
    """Find the research papers in the library that best match a query (hybrid BM25 + vector
    search, cross-encoder reranked). Returns papers with metadata and the best excerpts.
    No text is generated, so results are exactly what the papers say."""
    _guard(query)
    from vectorstore.hybrid_retriever import retrieve_with_papers

    results, papers = await anyio.to_thread.run_sync(
        lambda: retrieve_with_papers(query, k=max(1, min(excerpts, 10)), max_papers=max(1, min(max_papers, 20)))
    )
    return {
        "papers": _compact_papers(papers),
        "excerpts": [{
            "title": d.metadata.get("title"), "year": d.metadata.get("year"),
            "section": d.metadata.get("section"), "doi": d.metadata.get("doi"),
            "text": d.page_content.split("\n", 2)[-1][:1500], "score": round(float(s), 3),
        } for d, s in results],
    }


@mcp.tool()
async def explore_knowledge_graph(question_or_entities: str) -> dict[str, Any]:
    """Explore relationships in the literature knowledge graph (protein sources, proteins,
    functional properties, processing methods, applications, methods, themes). Example:
    "pea protein, solubility" or "Which processing methods improve soy protein gelation?".
    Returns multi-hop findings (concepts linked to all the given entities), strongest links,
    evidence sentences and supporting papers."""
    from knowledge_graph.query import explore, load_graph, match_entities, stats

    g = load_graph()
    entities = match_entities(question_or_entities, g)
    if not entities:
        raise ToolError(f"No known entities found in the input. Graph: {stats(g)}")
    facts = explore(entities, g, question=question_or_entities)
    return {
        "entities": [{"name": e["name"], "type": e["type"], "papers": e["paper_count"]} for e in facts["entities"]],
        "findings": [{k: f[k] for k in ("entity", "type", "support_papers", "links")} for f in facts["findings"]],
        "strongest_links": [
            {k: n[k] for k in ("source", "relation", "target", "positive", "negative")} | {"papers": len(n["papers"])}
            for e in facts["entities"] for n in e["top_neighbors"][:6]
        ],
        "evidence": [{"sentence": ev["sentence"], "paper_id": ev["paper_id"]}
                     for f in facts["findings"][:5] for ev in f.get("evidence", [])],
        "papers": _compact_papers(facts["papers"]),
    }


@mcp.tool()
def list_datasets() -> dict[str, Any]:
    """List the data tables available for SQL, with columns, types, row counts and the
    categorical values of text columns."""
    from database.db_manager import get_schema_description, list_tables

    return {"tables": list_tables(), "schema": get_schema_description(), "dialect": settings.sql_dialect}


@mcp.tool()
def run_readonly_sql(sql: str) -> dict[str, Any]:
    """Run one read-only SQL query (SELECT / WITH / UNION) over the research tables.
    Writes, DDL, PRAGMA/ATTACH and file functions are rejected; results are capped at
    SQL_ROW_LIMIT rows. Call list_datasets first to see the schema."""
    from database.db_manager import UnsafeSQLError, run_sql

    try:
        df = run_sql(sql)
    except UnsafeSQLError as e:
        raise ToolError(f"Rejected: {e}") from e
    except Exception as e:  # noqa: BLE001
        raise ToolError(f"SQL error: {str(e).splitlines()[0]}") from e
    return {"row_count": len(df), "columns": [str(c) for c in df.columns],
            "rows": df.head(settings.sql_row_limit).to_dict(orient="records")}


@mcp.tool()
async def plot_numbers(request: str) -> list:
    """Chart numbers given directly in the request, e.g.
    "bar chart of protein g/100 g: soy 36.5, lentil 24.6, pea 23.1" or a small CSV/markdown
    table. Returns a short summary and the PNG chart."""
    _guard(request)
    from agents.viz_agent import run_viz_agent

    result = await anyio.to_thread.run_sync(run_viz_agent, request)
    if not result.get("plot"):
        raise ToolError(result.get("answer", "Could not plot the data."))
    return [result["answer"], Image(path=result["plot"]["file_path"])]


def main() -> None:
    parser = argparse.ArgumentParser(description="MCP server for the food-protein research assistant")
    parser.add_argument("--http", action="store_true", help="Serve streamable HTTP instead of stdio")
    args = parser.parse_args()
    if args.http:
        mcp.run(transport="streamable-http", host=settings.mcp_host, port=settings.mcp_port)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
