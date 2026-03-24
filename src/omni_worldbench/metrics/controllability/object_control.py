"""Object control metric using VQA paradigm."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image

from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.registry import register_metric
from omni_worldbench.types import ExtractionResult, MetricResult, VideoInfo


@register_metric("object_control", dimension="controllability")
class ObjectControl(MetricBase):
    """Measures whether specified objects appear in the generated video.

    Uses VQA paradigm: for each entity in the prompt, asks the VLM
    "Does [entity] appear in this video?" Score = fraction of detected entities.
    """

    requires_extraction: set[str] = set()
    requires_vlm = True

    def compute(
        self,
        frames: np.ndarray,
        prompt,
        video_info: VideoInfo,
        extraction: Optional[ExtractionResult] = None,
        vlm=None,
    ) -> MetricResult:
        if not prompt.entities:
            return MetricResult(
                name=self.name, score=1.0,
                diagnostics={"note": "no_entities_specified"},
            )

        if vlm is None:
            return MetricResult(
                name=self.name, score=0.5,
                diagnostics={"error": "no_vlm_backend"},
            )

        T = frames.shape[0]
        # Sample representative frames
        num_sample = min(T, 8)
        indices = np.linspace(0, T - 1, num_sample, dtype=int)
        sample_images = [Image.fromarray(frames[i]) for i in indices]

        detected = 0
        entity_results = {}

        for entity in prompt.entities:
            question = (
                f"These are representative frames sampled from a video (in chronological order). "
                f"Does the object '{entity.name}' appear anywhere in this video?"
            )
            is_present = vlm.query_yes_no(question, sample_images)
            entity_results[entity.name] = is_present
            if is_present:
                detected += 1

        score = detected / len(prompt.entities)

        return MetricResult(
            name=self.name,
            score=score,
            raw_score=score,
            diagnostics={
                "entity_results": entity_results,
                "detected": detected,
                "total": len(prompt.entities),
            },
        )
