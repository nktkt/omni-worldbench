"""Result serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omni_worldbench.types import EvaluationResult, MetricResult


def result_to_dict(result: EvaluationResult) -> dict[str, Any]:
    """Serialize an EvaluationResult to a JSON-compatible dict."""
    dimensions = {}
    for dim_name, dim_result in result.dimensions.items():
        metrics = {}
        for m_name, m_result in dim_result.metric_results.items():
            metrics[m_name] = {
                "score": m_result.score,
                "raw_score": m_result.raw_score,
                "diagnostics": m_result.diagnostics,
            }
        dimensions[dim_name] = {
            "score": dim_result.score,
            "metrics": metrics,
        }

    return {
        "video_path": str(result.video_path),
        "prompt_id": result.prompt_id,
        "composite_score": result.composite_score,
        "agentic_score": result.agentic_score,
        "dimensions": dimensions,
        "metadata": result.metadata,
    }


def save_results(results: list[EvaluationResult], output_path: str | Path) -> None:
    """Save evaluation results to a JSON file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = [result_to_dict(r) for r in results]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str, ensure_ascii=False)


def load_results(path: str | Path) -> list[dict[str, Any]]:
    """Load evaluation results from a JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)
