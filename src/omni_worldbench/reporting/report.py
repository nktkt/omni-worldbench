"""Report generation (JSON, CSV, console)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from omni_worldbench.reporting.results import result_to_dict
from omni_worldbench.types import EvaluationResult


def print_summary(results: list[EvaluationResult], title: str = "Evaluation Results") -> None:
    """Print a summary table to the console."""
    console = Console()
    table = Table(title=title)

    table.add_column("Video", style="cyan")
    table.add_column("Prompt ID", style="magenta")
    table.add_column("Composite", justify="right", style="green")

    # Collect all dimension names
    all_dims: set[str] = set()
    for r in results:
        all_dims.update(r.dimensions.keys())
    for dim in sorted(all_dims):
        table.add_column(dim.capitalize(), justify="right")

    if any(r.agentic_score is not None for r in results):
        table.add_column("AgenticScore", justify="right", style="bold")

    for r in results:
        row = [
            Path(r.video_path).name,
            r.prompt_id,
            f"{r.composite_score:.3f}",
        ]
        for dim in sorted(all_dims):
            if dim in r.dimensions:
                row.append(f"{r.dimensions[dim].score:.3f}")
            else:
                row.append("-")
        if any(res.agentic_score is not None for res in results):
            row.append(f"{r.agentic_score:.3f}" if r.agentic_score is not None else "-")
        table.add_row(*row)

    console.print(table)


def export_csv(results: list[EvaluationResult], output_path: str | Path) -> None:
    """Export results to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Collect all dimension and metric names
    all_dims: set[str] = set()
    all_metrics: set[str] = set()
    for r in results:
        all_dims.update(r.dimensions.keys())
        for dim in r.dimensions.values():
            all_metrics.update(dim.metric_results.keys())

    fieldnames = ["video_path", "prompt_id", "composite_score", "agentic_score"]
    # Add dimension-level scores
    for dim_name in sorted(all_dims):
        fieldnames.append(f"dim_{dim_name}")
    fieldnames.extend(sorted(all_metrics))

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row: dict[str, Any] = {
                "video_path": str(r.video_path),
                "prompt_id": r.prompt_id,
                "composite_score": f"{r.composite_score:.4f}",
                "agentic_score": f"{r.agentic_score:.4f}" if r.agentic_score is not None else "",
            }
            for dim_name in sorted(all_dims):
                if dim_name in r.dimensions:
                    row[f"dim_{dim_name}"] = f"{r.dimensions[dim_name].score:.4f}"
                else:
                    row[f"dim_{dim_name}"] = ""
            for dim in r.dimensions.values():
                for m_name, m_result in dim.metric_results.items():
                    row[m_name] = f"{m_result.score:.4f}"
            writer.writerow(row)
