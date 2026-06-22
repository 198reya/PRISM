"""
scripts/ingest_contracts.py
------------------------------
Bulk ingest contract PDFs: parse → clause-aware chunk → save.

Indexing into the vector store (BM25 + FAISS) happens in Phase 5 — this
script's job is purely parsing + chunking + persisting chunks to disk in
a format Phase 5 can load directly.

Usage
-----
    python scripts/ingest_contracts.py --contracts-dir data/raw/contracts
    python scripts/ingest_contracts.py --contracts-dir data/raw/contracts --parser pymupdf
    python scripts/ingest_contracts.py --contracts-dir data/raw/contracts --compare-parsers
"""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from legal_rag.ingestion.legal_chunker import chunk_document
from legal_rag.ingestion.parsers import get_parser, parse_with_both
from legal_rag.utils.logging import get_logger

app = typer.Typer(help="Ingest contract PDFs: parse + chunk + save")
console = Console()
logger = get_logger(__name__)


@app.command()
def main(
    contracts_dir: Path = typer.Option(
        Path("data/raw/contracts"), "--contracts-dir",
        help="Directory containing contract PDF files",
    ),
    output_dir: Path = typer.Option(
        Path("data/processed"), "--output-dir",
        help="Where to save chunked output (chunks.jsonl)",
    ),
    parser: str = typer.Option(
        "pdfplumber", "--parser",
        help="'pdfplumber' (default, better for tables) or 'pymupdf' (faster)",
    ),
    chunk_size: int = typer.Option(2000, "--chunk-size", help="Target chunk size in characters"),
    chunk_overlap: int = typer.Option(250, "--chunk-overlap"),
    min_chunk_size: int = typer.Option(200, "--min-chunk-size"),
    compare_parsers: bool = typer.Option(
        False, "--compare-parsers",
        help="Parse every file with BOTH parsers and report a comparison instead of saving",
    ),
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    if not contracts_dir.exists():
        console.print(f"[red]✗[/red] {contracts_dir} not found.")
        console.print(
            "  Create it and add contract PDFs, e.g.:\n"
            f"  mkdir -p {contracts_dir}\n"
            f"  (then copy .pdf files into it)"
        )
        raise typer.Exit(1)

    pdf_files = sorted(contracts_dir.glob("*.pdf"))
    if not pdf_files:
        console.print(f"[yellow]⚠[/yellow] No .pdf files found in {contracts_dir}")
        raise typer.Exit(1)

    console.print(f"Found {len(pdf_files)} PDF(s) in {contracts_dir}")

    if compare_parsers:
        _run_parser_comparison(pdf_files, chunk_size, chunk_overlap, min_chunk_size)
        return

    console.print(f"Using parser: [bold]{parser}[/bold]")
    parser_instance = get_parser(parser)

    all_chunks: list[dict] = []
    for pdf_path in pdf_files:
        console.print(f"  Parsing {pdf_path.name}...")
        doc = parser_instance.parse(pdf_path)

        if not doc.text.strip():
            console.print(f"    [yellow]⚠[/yellow] No text extracted — skipping")
            continue

        chunks = chunk_document(
            doc.text,
            source_path=str(pdf_path),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_size=min_chunk_size,
        )

        for chunk in chunks:
            all_chunks.append({
                "text": chunk.text,
                "section_id": chunk.section_id,
                "chunk_index": chunk.chunk_index,
                "is_split_clause": chunk.is_split_clause,
                "source_file": pdf_path.name,
                "parser": parser,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
            })

        console.print(f"    [green]✓[/green] {len(chunks)} chunks ({doc.page_count} pages)")

    output_path = output_dir / "chunks.jsonl"
    with open(output_path, "w", encoding="utf-8") as f:
        for chunk_dict in all_chunks:
            f.write(json.dumps(chunk_dict, ensure_ascii=False) + "\n")

    console.print(
        f"\n[green]✓[/green] {len(all_chunks)} total chunks from {len(pdf_files)} contract(s) "
        f"→ {output_path}"
    )
    console.print("\nNext step: Phase 5 — index these chunks into BM25 + FAISS retrieval stores.")


def _run_parser_comparison(
    pdf_files: list[Path], chunk_size: int, chunk_overlap: int, min_chunk_size: int
) -> None:
    """Parse each file with both parsers, report chunk count + char count
    differences. Feeds the eval dashboard's parser A/B comparison (Phase 7)."""
    table = Table(title="Parser comparison: pdfplumber vs pymupdf")
    table.add_column("File", style="bold")
    table.add_column("pdfplumber chars", justify="right")
    table.add_column("pymupdf chars", justify="right")
    table.add_column("pdfplumber chunks", justify="right")
    table.add_column("pymupdf chunks", justify="right")

    for pdf_path in pdf_files:
        console.print(f"  Comparing {pdf_path.name}...")
        results = parse_with_both(pdf_path)

        plumber_doc = results["pdfplumber"]
        mupdf_doc = results["pymupdf"]

        plumber_chunks = chunk_document(
            plumber_doc.text, str(pdf_path), chunk_size, chunk_overlap, min_chunk_size
        )
        mupdf_chunks = chunk_document(
            mupdf_doc.text, str(pdf_path), chunk_size, chunk_overlap, min_chunk_size
        )

        table.add_row(
            pdf_path.name,
            f"{len(plumber_doc.text):,}",
            f"{len(mupdf_doc.text):,}",
            str(len(plumber_chunks)),
            str(len(mupdf_chunks)),
        )

    console.print(table)
    console.print(
        "\n[dim]Large discrepancies in char count usually indicate one parser "
        "is failing on tables/multi-column layout that the other handles. "
        "pdfplumber typically wins on contracts with pricing tables or "
        "multi-column exhibits.[/dim]"
    )


if __name__ == "__main__":
    app()