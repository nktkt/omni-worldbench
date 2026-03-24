"""Imaging quality metric using no-reference image quality assessment."""

from __future__ import annotations

from typing import Optional

import numpy as np

from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.registry import register_metric
from omni_worldbench.types import ExtractionResult, MetricResult, VideoInfo


@register_metric("imaging_quality", dimension="quality")
class ImagingQuality(MetricBase):
    """No-reference image quality assessment.

    Computes quality using Laplacian variance (sharpness) and
    brightness/contrast statistics as a lightweight proxy for MUSIQ/NIQE.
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
        import cv2

        T = frames.shape[0]
        if T == 0:
            return MetricResult(name=self.name, score=0.0)

        # Sample up to 16 frames for efficiency
        indices = np.linspace(0, T - 1, min(T, 16), dtype=int)
        sampled = frames[indices]

        scores = []
        for frame in sampled:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

            # Sharpness via Laplacian variance (higher = sharper)
            lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            sharpness = min(lap_var / 500.0, 1.0)  # normalize to ~[0,1]

            # Brightness quality (penalize too dark or too bright)
            mean_brightness = gray.mean() / 255.0
            brightness_score = 1.0 - 2.0 * abs(mean_brightness - 0.5)
            brightness_score = max(0.0, brightness_score)

            # Contrast via standard deviation
            contrast = min(gray.std() / 80.0, 1.0)

            # Composite per-frame quality
            q = 0.5 * sharpness + 0.25 * brightness_score + 0.25 * contrast
            scores.append(q)

        per_frame = np.array(scores, dtype=np.float32)
        score = float(np.mean(per_frame))

        return MetricResult(
            name=self.name,
            score=np.clip(score, 0.0, 1.0),
            raw_score=score,
            per_frame=per_frame,
            diagnostics={"num_frames_sampled": len(indices)},
        )
