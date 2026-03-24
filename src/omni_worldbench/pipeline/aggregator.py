"""Score normalization and aggregation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from omni_worldbench.constants import DEFAULT_DIMENSION_WEIGHTS, METRIC_NORM_RANGES
from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.suite.schema import PromptSpec
from omni_worldbench.types import (
    Dimension,
    DimensionResult,
    EvaluationResult,
    MetricResult,
)


def normalize_score(metric_name: str, raw_score: float) -> float:
    """Normalize a raw metric score to [0, 1] using calibrated ranges."""
    if metric_name in METRIC_NORM_RANGES:
        lo, hi = METRIC_NORM_RANGES[metric_name]
        if hi - lo < 1e-6:
            return raw_score
        return float(np.clip((raw_score - lo) / (hi - lo), 0.0, 1.0))
    return float(np.clip(raw_score, 0.0, 1.0))


def aggregate_results(
    video_path: Path,
    prompt: PromptSpec,
    metric_results: dict[str, MetricResult],
    metrics: list[MetricBase],
) -> EvaluationResult:
    """Aggregate per-metric results into dimension-level and composite scores."""

    # Group metrics by dimension
    dim_metrics: dict[str, list[MetricResult]] = {}
    for metric in metrics:
        dim = metric.dimension
        if metric.name in metric_results:
            dim_metrics.setdefault(dim, []).append(metric_results[metric.name])

    # Compute dimension scores
    dimensions: dict[str, DimensionResult] = {}
    for dim_name, results in dim_metrics.items():
        try:
            dim_enum = Dimension(dim_name)
        except ValueError:
            dim_enum = Dimension.QUALITY  # fallback

        scores = [r.score for r in results if r.score is not None]
        dim_score = float(np.mean(scores)) if scores else 0.0

        dimensions[dim_name] = DimensionResult(
            dimension=dim_enum,
            score=dim_score,
            metric_results={r.name: r for r in results},
        )

    # AgenticScore (if computed)
    agentic_score = None
    if "agentic_score" in metric_results:
        agentic_score = metric_results["agentic_score"].score

    return EvaluationResult(
        video_path=video_path,
        prompt_id=prompt.prompt_id,
        dimensions=dimensions,
        agentic_score=agentic_score,
    )
