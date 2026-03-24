"""Model comparison leaderboard."""

from __future__ import annotations

from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

from omni_worldbench.types import EvaluationResult


def generate_leaderboard(
    model_results: dict[str, list[EvaluationResult]],
    sort_by: str = "composite",
) -> None:
    """Generate a leaderboard comparing multiple models.

    Args:
        model_results: dict mapping model_name -> list of EvaluationResult
        sort_by: column to sort by ("composite", "agentic", or a dimension name)
    """
    console = Console()
    table = Table(title="Model Leaderboard")

    table.add_column("Rank", justify="right", style="bold")
    table.add_column("Model", style="cyan")
    table.add_column("Composite", justify="right", style="green")

    # Collect all dimensions
    all_dims: set[str] = set()
    for results in model_results.values():
        for r in results:
            all_dims.update(r.dimensions.keys())

    for dim in sorted(all_dims):
        table.add_column(dim.capitalize(), justify="right")
    table.add_column("AgenticScore", justify="right", style="bold")
    table.add_column("N", justify="right", style="dim")

    # Compute per-model averages
    rows: list[dict[str, Any]] = []
    for model_name, results in model_results.items():
        composites = [r.composite_score for r in results]
        agenticscores = [r.agentic_score for r in results if r.agentic_score is not None]

        row: dict[str, Any] = {
            "model": model_name,
            "composite": float(np.mean(composites)) if composites else 0.0,
            "agentic": float(np.mean(agenticscores)) if agenticscores else None,
            "n": len(results),
        }

        for dim in sorted(all_dims):
            dim_scores = []
            for r in results:
                if dim in r.dimensions:
                    dim_scores.append(r.dimensions[dim].score)
            row[dim] = float(np.mean(dim_scores)) if dim_scores else None

        rows.append(row)

    # Sort
    sort_key = sort_by if sort_by != "composite" else "composite"
    rows.sort(key=lambda x: x.get(sort_key, 0) or 0, reverse=True)

    for rank, row in enumerate(rows, 1):
        table_row = [
            str(rank),
            row["model"],
            f"{row['composite']:.3f}",
        ]
        for dim in sorted(all_dims):
            val = row.get(dim)
            table_row.append(f"{val:.3f}" if val is not None else "-")
        agentic = row.get("agentic")
        table_row.append(f"{agentic:.3f}" if agentic is not None else "-")
        table_row.append(str(row["n"]))
        table.add_row(*table_row)

    console.print(table)
