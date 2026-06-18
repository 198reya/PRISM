"""
scripts/build_labeled_dataset.py
---------------------------------
Combines raw CUAD + ACORD queries into a single labeled CSV for classifier
training. Run this after download_datasets.py.

Pipeline (order matters)
-------------------------
  1. Load CUAD → derive labels → deduplicate  (~338 unique queries)
     Note: CUAD reuses the same ~41 questions across 510 contracts,
     so post-dedup count is much smaller than raw count. This is expected.
  2. Load ACORD → derive labels → deduplicate against existing
  3. COUNT what we actually have per class (post-dedup)
  4. Generate synthetic queries to fill gaps toward class targets
  5. Augment with synonyms — NOT deduped (augmented variants are
     intentionally different training examples)
  6. Stratified train/val/test split → save CSVs

Usage
-----
    python scripts/build_labeled_dataset.py
    python scripts/build_labeled_dataset.py --inspect
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table
from sklearn.model_selection import train_test_split

from legal_rag.classifier.legal_data import (
    ALL_LABELS,
    DENSE,
    HYBRID,
    NO_RETRIEVAL,
    SPARSE,
    augment_with_synonyms,
    derive_label,
    generate_synthetic_queries,
)
from legal_rag.utils.logging import get_logger

app = typer.Typer(help="Build labeled training dataset from CUAD + ACORD + synthetic")
console = Console()
logger = get_logger(__name__)

# Target number of examples per class in the final dataset.
# Synthetic generation fills the gap between what real data provides and these targets.
_TARGET_PER_CLASS = {
    SPARSE:       300,
    DENSE:        300,
    HYBRID:       300,
    NO_RETRIEVAL:  80,
}


@app.command()
def main(
    raw_dir: Path = typer.Option(Path("data/raw"), "--raw-dir"),
    output_dir: Path = typer.Option(Path("data/processed"), "--output-dir"),
    splits_dir: Path = typer.Option(Path("data/splits"), "--splits-dir"),
    no_synthetic: bool = typer.Option(False, "--no-synthetic"),
    augment: bool = typer.Option(True, "--augment/--no-augment"),
    augment_ratio: float = typer.Option(0.30, "--augment-ratio"),
    seed: int = typer.Option(42, "--seed"),
    inspect: bool = typer.Option(False, "--inspect"),
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # ── Step 1: Load + label real data ───────────────────────────────────────
    records: list[dict[str, str]] = []

    cuad_path = raw_dir / "cuad_queries.jsonl"
    if cuad_path.exists():
        cuad = _load_jsonl(cuad_path)
        for row in cuad:
            records.append({
                "query": row["query"],
                "label": derive_label(row["query"]),
                "source": "cuad",
            })
        console.print(f"[green]✓[/green] Loaded {len(cuad):,} raw CUAD queries")
    else:
        console.print(f"[yellow]⚠[/yellow] {cuad_path} not found — run download_datasets.py first")

    acord_path = raw_dir / "acord_queries.jsonl"
    if acord_path.exists():
        acord = _load_jsonl(acord_path)
        for row in acord:
            records.append({
                "query": row["query"],
                "label": derive_label(row["query"]),
                "source": "acord",
            })
        console.print(f"[green]✓[/green] Loaded {len(acord):,} ACORD queries")
    else:
        console.print("[yellow]⚠[/yellow] ACORD not found — will use synthetic dense/hybrid")

    # ── Step 2: Deduplicate BEFORE computing gaps ─────────────────────────────
    # CUAD repeats the same ~41 questions across 510 contracts → expect ~338 unique.
    seen: set[str] = set()
    deduped: list[dict[str, str]] = []
    for rec in records:
        key = rec["query"].lower().strip()
        if key not in seen:
            seen.add(key)
            deduped.append(rec)

    console.print(
        f"[green]✓[/green] After deduplication: {len(deduped):,} unique queries "
        f"({len(records) - len(deduped):,} duplicates removed)"
    )
    _print_distribution(deduped, title="Real data distribution (post-dedup)")

    # ── Step 3: Generate synthetic to fill gaps (uses ACTUAL post-dedup counts) ──
    if not no_synthetic:
        current = Counter(r["label"] for r in deduped)
        n_dense   = max(0, _TARGET_PER_CLASS[DENSE]        - current.get(DENSE, 0))
        n_hybrid  = max(0, _TARGET_PER_CLASS[HYBRID]       - current.get(HYBRID, 0))
        n_no_ret  = max(0, _TARGET_PER_CLASS[NO_RETRIEVAL] - current.get(NO_RETRIEVAL, 0))
        n_sparse  = max(0, _TARGET_PER_CLASS[SPARSE]       - current.get(SPARSE, 0))

        synthetic = generate_synthetic_queries(
            n_dense=n_dense,
            n_hybrid=n_hybrid,
            seed=seed,
        )
        deduped.extend(synthetic)

        if n_no_ret > 0:
            deduped.extend(_no_retrieval_examples(n_no_ret))

        if n_sparse > 0:
            deduped.extend(_sparse_examples(n_sparse, rng))

        console.print(
            f"[green]✓[/green] Added synthetic: "
            f"{n_dense} dense | {n_hybrid} hybrid | "
            f"{n_sparse} sparse | {n_no_ret} no_retrieval"
        )

    # ── Step 4: Synonym augmentation (NOT deduped — variants are valid training data)
    if augment:
        augmented = []
        for rec in deduped:
            if rng.random() < augment_ratio:
                new_query = augment_with_synonyms(rec["query"], rng)
                if new_query != rec["query"]:
                    augmented.append({
                        "query": new_query,
                        "label": rec["label"],
                        "source": rec["source"] + "_aug",
                    })
        deduped.extend(augmented)
        console.print(f"[green]✓[/green] Augmented {len(augmented)} synonym variants added")

    _print_distribution(deduped, title="Final dataset distribution")

    if inspect:
        return

    # ── Step 5: Split + save ─────────────────────────────────────────────────
    df = pd.DataFrame(deduped)
    labels = df["label"].tolist()

    train_df, temp_df = train_test_split(
        df, test_size=0.20, stratify=labels, random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"].tolist(), random_state=seed
    )

    full_path = output_dir / "legal_queries_labeled.csv"
    df.to_csv(full_path, index=False)
    console.print(f"\n[green]✓[/green] Full dataset ({len(df):,} rows) → {full_path}")

    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        path = splits_dir / f"{name}.csv"
        split_df.to_csv(path, index=False)
        console.print(f"[green]✓[/green] {name:5s} ({len(split_df):,} rows) → {path}")

    console.print(
        "\nNext step: [bold]lar-train --config configs/classifier_config.yaml[/bold]"
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _no_retrieval_examples(n: int) -> list[dict[str, str]]:
    templates = [
        "What is a warranty?", "Define indemnification.", "What does force majeure mean?",
        "Hello, can you help me review this contract?", "What is a non-disclosure agreement?",
        "Explain what arbitration is.", "What is a breach of contract?",
        "Define governing law.", "What is an assignment clause?",
        "What does liability mean in a contract?", "Hi, I need help with a contract.",
        "What is the difference between a warranty and a representation?",
        "Can you explain what a limitation of liability clause does?",
        "What is an NDA?", "Define intellectual property.",
    ]
    rng = random.Random(99)
    selected = (templates * ((n // len(templates)) + 1))[:n]
    rng.shuffle(selected)
    return [{"query": q, "label": NO_RETRIEVAL, "source": "handcrafted"} for q in selected]


def _sparse_examples(n: int, rng: random.Random) -> list[dict[str, str]]:
    """Synthetic sparse queries to supplement CUAD if needed."""
    clause_types = [
        "indemnification", "limitation of liability", "termination", "governing law",
        "arbitration", "confidentiality", "IP ownership", "assignment", "force majeure",
        "warranty", "audit rights", "payment terms", "renewal", "change of control",
        "non-compete", "non-solicitation", "insurance", "liquidated damages",
    ]
    templates = [
        "Does the agreement contain a {clause} clause?",
        "Find the {clause} provision in the contract.",
        "Is there a {clause} section in this agreement?",
        "Locate all {clause} language in the document.",
        "Does this contract include {clause} terms?",
        "What does the contract say about {clause}?",
        "Identify the {clause} clause.",
        "Is {clause} mentioned in this agreement?",
    ]
    results = []
    for i in range(n):
        clause = rng.choice(clause_types)
        template = rng.choice(templates)
        results.append({
            "query": template.format(clause=clause),
            "label": SPARSE,
            "source": "synthetic",
        })
    return results


def _print_distribution(records: list[dict], title: str = "Label distribution") -> None:
    counts = Counter(r["label"] for r in records)
    total = len(records)
    table = Table(title=title, show_header=True)
    table.add_column("Label", style="bold")
    table.add_column("Count", justify="right")
    table.add_column("Share", justify="right")
    for label in ALL_LABELS:
        count = counts.get(label, 0)
        table.add_row(label, str(count), f"{count/total*100:.1f}%" if total else "0%")
    table.add_row("TOTAL", str(total), "100%", style="bold")
    console.print(table)


if __name__ == "__main__":
    app()