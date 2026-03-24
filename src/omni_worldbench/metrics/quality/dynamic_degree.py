"""Dynamic degree metric measuring video content change."""

from __future__ import annotations

from typing import Optional

import numpy as np

from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.registry import register_metric
from omni_worldbench.types import ExtractionResult, MetricResult, VideoInfo


@register_metric("dynamic_degree", dimension="quality")
class DynamicDegree(MetricBase):
    """Measures how much the video content changes over time.

    Uses optical flow magnitude statistics to quantify dynamism.
    A completely static video scores 0; appropriate motion scores higher.
    """

    requires_extraction: set[str] = {"optical_flow"}
    requires_vlm = False

    def compute(
        self,
        frames: np.ndarray,
        prompt,
        video_info: VideoInfo,
        extraction: Optional[ExtractionResult] = None,
        vlm=None,
    ) -> MetricResult:
        if extraction is None or extraction.flow_magnitudes is None:
            # Fallback: compute pixel differences
            return self._compute_from_pixels(frames)

        flow_mag = extraction.flow_magnitudes  # (T-1, H, W)

        if flow_mag.shape[0] == 0:
            return MetricResult(name=self.name, score=0.0)

        # Mean flow magnitude per frame
        mean_flow = np.mean(flow_mag, axis=(1, 2))  # (T-1,)

        # Overall dynamic degree: normalized mean flow
        # Empirical range: [0, 20] pixels
        overall_mean = float(np.mean(mean_flow))
        score = min(overall_mean / 10.0, 1.0)

        # Temporal variation (penalize constant motion as less dynamic)
        temporal_std = float(np.std(mean_flow))
        variation_bonus = min(temporal_std / 5.0, 0.2)

        score = min(score + variation_bonus, 1.0)

        return MetricResult(
            name=self.name,
            score=np.clip(score, 0.0, 1.0),
            raw_score=overall_mean,
            diagnostics={
                "mean_flow": overall_mean,
                "temporal_std": temporal_std,
                "variation_bonus": variation_bonus,
            },
        )

    def _compute_from_pixels(self, frames: np.ndarray) -> MetricResult:
        """Fallback when optical flow is not available."""
        import cv2

        T = frames.shape[0]
        if T < 2:
            return MetricResult(name=self.name, score=0.0)

        diffs = []
        for i in range(T - 1):
            gray1 = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
            gray2 = cv2.cvtColor(frames[i + 1], cv2.COLOR_RGB2GRAY).astype(np.float32)
            diffs.append(np.mean(np.abs(gray2 - gray1)))

        mean_diff = float(np.mean(diffs))
        score = min(mean_diff / 30.0, 1.0)

        return MetricResult(
            name=self.name,
            score=np.clip(score, 0.0, 1.0),
            raw_score=mean_diff,
            diagnostics={"method": "pixel_diff", "mean_diff": mean_diff},
        )
