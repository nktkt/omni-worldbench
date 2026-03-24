"""InterCov: Semantic validity / interaction coverage metric."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image

from omni_worldbench.constants import VLM_DEFAULT_NUM_FRAMES
from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.registry import register_metric
from omni_worldbench.types import ExtractionResult, MetricResult, VideoInfo


@register_metric("intercov", dimension="interaction")
class InterCov(MetricBase):
    """Semantic validity of interaction effects (InterCov).

    InterCov = (1/|O|) × Σ_{o∈O} I(v_o = 1)

    Where O is the set of expected interaction outcomes and v_o is a binary
    VLM verification of whether each outcome actually occurred in the video.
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
        if not prompt.events:
            return MetricResult(
                name=self.name, score=1.0,
                diagnostics={"note": "no_events_specified"},
            )

        if vlm is None:
            return MetricResult(
                name=self.name, score=0.5,
                diagnostics={"error": "no_vlm_backend"},
            )

        T = frames.shape[0]
        num_sample = min(T, VLM_DEFAULT_NUM_FRAMES)
        indices = np.linspace(0, T - 1, num_sample, dtype=int)
        sample_images = [Image.fromarray(frames[i]) for i in indices]

        # Collect expected outcomes from events
        outcomes = []
        for event in prompt.events:
            outcome = event.expected_outcome or event.description
            outcomes.append(outcome)

        if not outcomes:
            return MetricResult(name=self.name, score=1.0)

        # Query VLM for each outcome
        verified = 0
        outcome_results = {}

        for outcome in outcomes:
            question = (
                f"These are representative frames sampled from a video (in chronological order). "
                f"Based on the visual evidence across these frames, "
                f"did the following event/outcome actually happen in this video?\n\n"
                f"Event: {outcome}"
            )
            is_verified = vlm.query_yes_no(question, sample_images)
            outcome_results[outcome] = is_verified
            if is_verified:
                verified += 1

        # InterCov = fraction of verified outcomes
        score = verified / len(outcomes)

        return MetricResult(
            name=self.name,
            score=score,
            raw_score=score,
            diagnostics={
                "outcome_results": outcome_results,
                "verified": verified,
                "total_outcomes": len(outcomes),
            },
        )
