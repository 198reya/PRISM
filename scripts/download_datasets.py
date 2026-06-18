"""
scripts/download_datasets.py
-----------------------------
Downloads CUAD and ACORD from HuggingFace and saves raw files to data/raw/.

Usage
-----
    python scripts/download_datasets.py
    # or via CLI entrypoint:
    lar-download --output-dir data/raw

What gets downloaded
---------------------
  CUAD  (theatticusproject/cuad-qa)
        SQuAD-format QA dataset. 13,000+ clause-finding questions across
        510 commercial contracts. Fields: id, title, context, question, answers.

  ACORD (theatticusproject/acord)
        Attorney-written semantic queries against insurance/commercial clauses.
        Fields: query_id, query, corpus_id, text, score.
        Only 114 queries but high quality — all dense/hybrid in nature.
"""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from pathlib import Path

import typer
from rich.console import Console

from legal_rag.utils.logging import get_logger

app = typer.Typer(help="Download CUAD + ACORD datasets from HuggingFace")
console = Console()
logger = get_logger(__name__)


@app.command()
def main(
    output_dir: Path = typer.Option(
        Path("data/raw"),
        "--output-dir", "-o",
        help="Directory to save raw dataset files",
    ),
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    _download_cuad(output_dir)
    _download_acord(output_dir)

    console.print(f"\n[bold green]✓[/bold green] All datasets saved to [cyan]{output_dir}[/cyan]")
    console.print("Next step: [bold]python scripts/build_labeled_dataset.py[/bold]")


# ── CUAD ─────────────────────────────────────────────────────────────────────
# theatticusproject/cuad-qa uses an old HuggingFace script loader deprecated
# in datasets>=2.16. Download source zip from GitHub directly instead.
_CUAD_ZIP_URL = "https://github.com/TheAtticusProject/cuad/raw/main/data.zip"

def _download_cuad(output_dir: Path) -> None:
    console.print("\n[bold]Downloading CUAD from GitHub (TheAtticusProject/cuad)...[/bold]")
    console.print("  (~200 MB zip — this will take a minute)")

    try:
        with urllib.request.urlopen(_CUAD_ZIP_URL) as response:
            raw = response.read()
    except Exception as e:
        console.print(f"  [red]✗[/red] Download failed: {e}")
        raise typer.Exit(1)

    console.print("  [green]✓[/green] Downloaded. Extracting questions...")

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        json_files = [n for n in zf.namelist() if n.endswith("CUADv1.json")]
        if not json_files:
            json_files = [n for n in zf.namelist() if n.endswith(".json")]
        if not json_files:
            console.print(f"  [red]✗[/red] JSON not found. Zip contents: {zf.namelist()[:10]}")
            raise typer.Exit(1)

        with zf.open(json_files[0]) as f:
            cuad_data = json.load(f)

    # Parse SQuAD format: data[].paragraphs[].qas[].question
    records = []
    for article in cuad_data.get("data", []):
        for para in article.get("paragraphs", []):
            context_snippet = para.get("context", "")[:300]
            for qa in para.get("qas", []):
                records.append({
                    "query_id": qa.get("id", ""),
                    "query": qa.get("question", ""),
                    "source": "cuad",
                    "context_snippet": context_snippet,
                })

    out_path = output_dir / "cuad_queries.jsonl"
    _write_jsonl(records, out_path)
    console.print(f"  [green]✓[/green] {len(records):,} queries → {out_path}")


# ── ACORD ─────────────────────────────────────────────────────────────────────
# ACORD has parquet files so load_dataset works. Wrapped in try/except because
# it's a small dataset (114 queries) — failure is non-fatal.

def _download_acord(output_dir: Path) -> None:
    console.print("\n[bold]Downloading ACORD (theatticusproject/acord)...[/bold]")

    try:
        from datasets import load_dataset
        ds = load_dataset("theatticusproject/acord", split="train")

        records = []
        for row in ds:
            query_text = row.get("query") or row.get("text") or row.get("question", "")
            if not query_text:
                continue
            records.append({
                "query_id": str(row.get("query_id", row.get("id", ""))),
                "query": query_text,
                "source": "acord",
                "context_snippet": "",
            })

        out_path = output_dir / "acord_queries.jsonl"
        _write_jsonl(records, out_path)
        console.print(f"  [green]✓[/green] {len(records):,} queries → {out_path}")

    except Exception as e:
        logger.warning("ACORD download failed: %s", e)
        console.print(f"  [yellow]⚠[/yellow] ACORD unavailable ({type(e).__name__}) — skipping.")
        console.print("  Dense/hybrid class will be covered by synthetic query generation.")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _write_jsonl(records: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    app()