"""Parallel/sequential metric execution."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import numpy as np

from omni_worldbench.backends.base import VLMBackend
from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.suite.schema import PromptSpec
from omni_worldbench.types import ExtractionResult, MetricResult, VideoInfo


def run_metrics(
    metrics: list[MetricBase],
    frames: np.ndarray,
    prompt: PromptSpec,
    video_info: VideoInfo,
    extraction: Optional[ExtractionResult] = None,
    vlm: Optional[VLMBackend] = None,
    num_workers: int = 1,
) -> dict[str, MetricResult]:
    """Run multiple metrics, optionally in parallel.

    GPU-bound metrics run sequentially. API-bound (VLM) metrics can run in parallel.
    """
    results: dict[str, MetricResult] = {}

    # Split metrics into parallelizable (VLM-based) and sequential (GPU/CPU)
    sequential_metrics = [m for m in metrics if not m.requires_vlm]
    parallel_metrics = [m for m in metrics if m.requires_vlm]

    # Run sequential metrics
    for metric in sequential_metrics:
        try:
            result = metric.compute(frames, prompt, video_info, extraction, None)
            results[metric.name] = result
        except Exception as e:
            results[metric.name] = MetricResult(
                name=metric.name, score=0.0,
                diagnostics={"error": str(e)},
            )

    # Run VLM metrics (parallelizable)
    if parallel_metrics and num_workers > 1:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {}
            for metric in parallel_metrics:
                future = executor.submit(
                    _compute_metric_safe,
                    metric, frames, prompt, video_info, extraction, vlm,
                )
                futures[future] = metric.name

            for future in as_completed(futures):
                name = futures[future]
                results[name] = future.result()
    else:
        for metric in parallel_metrics:
            results[metric.name] = _compute_metric_safe(
                metric, frames, prompt, video_info, extraction, vlm
            )

    return results


def _compute_metric_safe(
    metric: MetricBase,
    frames: np.ndarray,
    prompt: PromptSpec,
    video_info: VideoInfo,
    extraction: Optional[ExtractionResult],
    vlm: Optional[VLMBackend],
) -> MetricResult:
    """Compute a metric with error handling."""
    try:
        return metric.compute(frames, prompt, video_info, extraction, vlm)
    except Exception as e:
        return MetricResult(
            name=metric.name, score=0.0,
            diagnostics={"error": str(e)},
        )
