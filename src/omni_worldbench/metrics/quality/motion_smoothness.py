"""Motion smoothness metric using optical flow acceleration."""

from __future__ import annotations

from typing import Optional

import numpy as np

from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.registry import register_metric
from omni_worldbench.types import ExtractionResult, MetricResult, VideoInfo


@register_metric("motion_smoothness", dimension="quality")
class MotionSmoothness(MetricBase):
    """Measures motion smoothness via optical flow acceleration (second derivative).

    Smooth motion has low acceleration variance -> high score.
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
            return MetricResult(name=self.name, score=0.5, diagnostics={"error": "no_flow"})

        flow_mag = extraction.flow_magnitudes  # (T-1, H, W)
        T_minus_1 = flow_mag.shape[0]

        if T_minus_1 < 2:
            return MetricResult(name=self.name, score=1.0)

        # Mean flow magnitude per frame
        mean_flow = np.mean(flow_mag, axis=(1, 2))  # (T-1,)

        # Velocity (first derivative of flow magnitude)
        velocity = np.diff(mean_flow)  # (T-2,)

        # Acceleration (second derivative)
        if len(velocity) < 2:
            return MetricResult(name=self.name, score=1.0)

        acceleration = np.diff(velocity)  # (T-3,)
        accel_var = np.var(acceleration)

        # Normalize: lower acceleration variance -> higher smoothness
        # Empirical range: [0, 50]
        score = max(0.0, 1.0 - accel_var / 50.0)

        return MetricResult(
            name=self.name,
            score=np.clip(score, 0.0, 1.0),
            raw_score=float(accel_var),
            diagnostics={
                "acceleration_variance": float(accel_var),
                "mean_flow_per_frame": mean_flow.tolist(),
            },
        )
