"""Temporal flicker metric (ported from VBench)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.registry import register_metric
from omni_worldbench.types import ExtractionResult, MetricResult, VideoInfo


@register_metric("temporal_flicker", dimension="quality")
class TemporalFlicker(MetricBase):
    """Measures temporal consistency by computing inter-frame pixel differences.

    Low flicker (small differences) -> high score.
    Based on VBench temporal flickering metric.
    """

    requires_extraction: set[str] = set()
    requires_vlm = False

    def compute(
        self,
        frames: np.ndarray,
        prompt,
        video_info: VideoInfo,
        extraction: Optional[ExtractionResult] = None,
        vlm=None,
    ) -> MetricResult:
        T = frames.shape[0]
        if T < 2:
            return MetricResult(name=self.name, score=1.0)

        # Convert to grayscale float
        gray_frames = []
        for f in frames:
            gray_frames.append(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0)

        # Compute mean absolute difference between consecutive frames
        diffs = []
        for i in range(len(gray_frames) - 1):
            diff = np.mean(np.abs(gray_frames[i + 1] - gray_frames[i]))
            diffs.append(diff)

        per_frame = np.array(diffs, dtype=np.float32)
        mean_diff = float(np.mean(per_frame))

        # Invert: low flicker -> high score
        # Empirically, typical diff is in [0, 0.15] range
        score = max(0.0, 1.0 - mean_diff / 0.15)

        return MetricResult(
            name=self.name,
            score=np.clip(score, 0.0, 1.0),
            raw_score=mean_diff,
            per_frame=per_frame,
            diagnostics={"mean_frame_diff": mean_diff},
        )
