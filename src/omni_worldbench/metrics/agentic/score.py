"""AgenticScore: Integrated adaptive evaluation score."""

from __future__ import annotations

from typing import Optional

import numpy as np

from omni_worldbench.metrics.agentic.agents import (
    ControllabilityAgent,
    InteractionEffectAgent,
    VideoQualityAgent,
)
from omni_worldbench.metrics.agentic.weighting import compute_adaptive_weights
from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.registry import register_metric
from omni_worldbench.types import ExtractionResult, MetricResult, VideoInfo


@register_metric("agentic_score", dimension="agentic")
class AgenticScore(MetricBase):
    """Integrated AgenticScore using 3 evaluation agents + adaptive weighting.

    AgenticScore = w_1 × A_I + w_2 × A_G + w_3 × A_C

    Where:
        A_I = Interaction Effect Agent score
        A_G = Video Quality Agent score
        A_C = Controllability Agent score
        (w_1, w_2, w_3) = MLLM-determined adaptive weights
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
        if vlm is None:
            return MetricResult(
                name=self.name, score=0.5,
                diagnostics={"error": "no_vlm_backend"},
            )

        # Run three evaluation agents
        interaction_agent = InteractionEffectAgent()
        quality_agent = VideoQualityAgent()
        controllability_agent = ControllabilityAgent()

        a_i = interaction_agent.evaluate(frames, prompt.text, vlm)
        a_g = quality_agent.evaluate(frames, prompt.text, vlm)
        a_c = controllability_agent.evaluate(frames, prompt.text, vlm)

        # Compute adaptive weights
        w_i, w_g, w_c = compute_adaptive_weights(prompt.text, vlm)

        # AgenticScore = w1 * A_I + w2 * A_G + w3 * A_C
        score = w_i * a_i + w_g * a_g + w_c * a_c

        return MetricResult(
            name=self.name,
            score=np.clip(score, 0.0, 1.0),
            raw_score=score,
            diagnostics={
                "interaction_score": a_i,
                "quality_score": a_g,
                "controllability_score": a_c,
                "weight_interaction": w_i,
                "weight_quality": w_g,
                "weight_controllability": w_c,
            },
        )
