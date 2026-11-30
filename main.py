"""
Interactive CLI for the food-protein research assistant.

    python main.py                       # interactive loop, default thread
    python main.py --thread my-session   # named conversation thread (memory persists)
    python main.py --query "..."         # single non-interactive query
    python main.py --clear-cache         # drop all cached answers
"""
from __future__ import annotations

import argparse
import logging

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from config.settings import settings

logging.basicConfig(level=settings.log_level)
console = Console()


def render_result(result: dict) -> None:
    sectors = ", ".join(s for s in (result.get("sectors") or [result.get("sector", "?")]) if s)
    header = f"[bold cyan]agents: {sectors}[/bold cyan]"
    if result.get("from_cache"):
        header += f"  [dim](from cache, similarity={result.get('_cache_similarity')})[/dim]"
    out_guard = ((result.get("guardrails") or {}).get("output") or {})
    if out_guard.get("verdict") == "warn":
        header += "  [yellow]guardrail warning[/yellow]"

    console.print(Panel(Markdown(result.get("answer", "(no answer)")), title=header))
    for w in out_guard.get("warnings", []):
        console.print(f"[yellow]! {w}[/yellow]")
    if result.get("standalone_question") and result["standalone_question"] != result.get("_asked"):
        console.print(f"[dim]Interpreted as: {result['standalone_question']}[/dim]")
    if result.get("sql"):
        console.print(f"[dim]SQL:[/dim] {result['sql']}")
    if result.get("plot"):
        console.print(f"[green]Chart saved to:[/green] {result['plot']['file_path']}")
    if result.get("sources"):
        console.print("[dim]Sources:[/dim]")
        for s in result["sources"]:
            console.print(f"  [{s.get('n')}] {s.get('title') or s.get('source')} ({s.get('year') or 'n.d.'}), {s.get('section') or ''}")
    if result.get("papers"):
        console.print("[dim]Matching papers:[/dim]")
        for p in result["papers"]:
            link = f"  {p['url']}" if p.get("url") else ""
            console.print(f"  - {p.get('title')} ({p.get('year') or 'n.d.'}){link}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Food-protein research assistant (multi-agent RAG)")
    parser.add_argument("--thread", default=settings.default_thread_id, help="Conversation thread id")
    parser.add_argument("--query", default=None, help="Run a single query non-interactively")
    parser.add_argument("--clear-cache", action="store_true", help="Delete all cached answers and exit")
    args = parser.parse_args()

    if args.clear_cache:
        from vectorstore.chroma_store import get_cache_store

        get_cache_store().clear()
        console.print("Semantic answer cache cleared.")
        return

    from graph.orchestrator import ask

    if args.query:
        result = ask(args.query, thread_id=args.thread)
        result["_asked"] = args.query
        render_result(result)
        return

    console.print(Panel(
        "Food-protein research assistant\n"
        "Ask about the paper library, the data tables, the knowledge graph, or paste numbers to plot.\n"
        "Type 'exit' to quit.",
        title="Welcome",
    ))
    while True:
        try:
            query = console.input("[bold green]> [/bold green]")
        except (EOFError, KeyboardInterrupt):
            console.print("\nGoodbye.")
            break
        if not query.strip():
            continue
        if query.strip().lower() in ("exit", "quit"):
            console.print("Goodbye.")
            break
        try:
            result = ask(query, thread_id=args.thread)
            result["_asked"] = query
            render_result(result)
        except Exception as e:  # noqa: BLE001
            console.print(f"[bold red]Error:[/bold red] {e}")


if __name__ == "__main__":
    main()
