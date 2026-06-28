"""
scripts/demo.py
-----------------
Runs three representative queries through the full pipeline and prints
routing decisions, cited sections, and answers.

Designed for demos and interviews — single command, clear output.

Usage
-----
    python scripts/demo.py
    python scripts/demo.py --config configs/pipeline_config.yaml
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(help="Run demo queries through the legal RAG pipeline")
console = Console()

# Three queries that exercise all three routing strategies.
# Chosen to illustrate the routing decision visibly in the output.
DEMO_QUERIES = [
    {
        "query": "find the governing law clause",
        "expected_route": "sparse",
        "note": "Exact clause lookup — BM25 keyword search is optimal",
    },
    {
        "query": "what happens to confidential information after the agreement ends",
        "expected_route": "dense / hybrid fallback",
        "note": "Conceptual question — semantic search needed",
    },
    {
        "query": "compare how the two agreements handle return of confidential information",
        "expected_route": "hybrid",
        "note": "Comparative across documents — RRF fusion needed",
    },
]

_ROUTE_COLORS = {
    "sparse":       "blue",
    "dense":        "magenta",
    "hybrid":       "green",
    "no_retrieval": "dim",
}


@app.command()
def main(
    config: Path = typer.Option(
        Path("configs/pipeline_config.yaml"), "--config", "-c",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    console.rule("[bold]Legal Adaptive RAG — Demo")
    console.print(
        "\nRunning 3 queries that exercise sparse, dense, and hybrid routing.\n"
        "Each query's routing decision is shown alongside the answer.\n"
    )

    # Load pipeline
    console.print("[dim]Loading pipeline...[/dim]")
    try:
        from legal_rag.pipeline.pipeline import AdaptiveLegalRAG
        pipeline = AdaptiveLegalRAG.from_config(str(config))
    except Exception as e:
        console.print(f"[red]✗ Pipeline failed to load:[/red] {e}")
        console.print(
            "\n[dim]Make sure you have:\n"
            "  1. Trained the classifier (python scripts/train_classifier.py)\n"
            "  2. Ingested contracts (python scripts/ingest_contracts.py)\n"
            "  3. Built the index (see README Quick start step 4)\n"
            "  4. Set your LLM API key in .env or environment[/dim]"
        )
        raise typer.Exit(1)

    console.print("[green]✓[/green] Pipeline ready\n")

    for i, item in enumerate(DEMO_QUERIES, 1):
        query = item["query"]
        console.rule(f"[bold]Query {i} of {len(DEMO_QUERIES)}")
        console.print(f'[bold white]"{query}"[/bold white]')
        console.print(f"[dim]{item['note']}[/dim]\n")

        with console.status("Routing → retrieving → generating..."):
            result = pipeline.query(query, verbose=verbose)

        # Route decision
        rd = result.route_decision
        if rd:
            color = _ROUTE_COLORS.get(rd.strategy.value, "white")
            fallback_str = " [yellow](fallback)[/yellow]" if rd.fallback else ""
            console.print(
                f"Route:  [{color}]{rd.strategy.value}[/{color}]{fallback_str}  "
                f"conf={rd.confidence:.0%}  hops={result.hops}"
            )

        # Cited sections
        if result.cited_sections:
            cited_str = "  ·  ".join(
                f"§{c['section_id']} ({c['source_file']})"
                for c in result.cited_sections
                if c.get("section_id")
            )
            if cited_str:
                console.print(f"Cited:  {cited_str}")

        # Answer
        console.print()
        console.print(Panel(result.answer, border_style="dim", padding=(0, 1)))
        console.print()

    # Summary table
    console.rule("[bold]Routing summary")
    table = Table(show_header=True, header_style="bold")
    table.add_column("Query", max_width=45)
    table.add_column("Expected route")
    table.add_column("Actual route")
    table.add_column("Conf")
    table.add_column("Fallback")

    # Re-route without LLM to fill the table (uses classifier only)
    for item in DEMO_QUERIES:
        decision = pipeline._router.route(item["query"])
        color = _ROUTE_COLORS.get(decision.strategy.value, "white")
        table.add_row(
            item["query"][:44],
            item["expected_route"],
            f"[{color}]{decision.strategy.value}[/{color}]",
            f"{decision.confidence:.0%}",
            "yes" if decision.fallback else "no",
        )

    console.print(table)
    console.print(
        "\n[dim]Run the full evaluation dashboard:[/dim]\n"
        "  streamlit run src/legal_rag/evaluation/dashboard.py\n"
    )


if __name__ == "__main__":
    app()