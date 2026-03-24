"""InterOrder: Event temporal ordering metric."""

from __future__ import annotations

from itertools import combinations
from typing import Optional

import numpy as np
from PIL import Image

from omni_worldbench.constants import VLM_DEFAULT_NUM_FRAMES
from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.registry import register_metric
from omni_worldbench.types import ExtractionResult, MetricResult, VideoInfo


@register_metric("interorder", dimension="interaction")
class InterOrder(MetricBase):
    """Event temporal ordering accuracy.

    InterOrder = 2K_s / (K × (K - 1))

    Where K is the number of expected events and K_s is the number of
    correctly ordered event pairs as verified by a VLM.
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
        events = prompt.events
        if len(events) < 2:
            return MetricResult(
                name=self.name, score=1.0,
                diagnostics={"note": "fewer_than_2_events"},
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

        # Sort events by expected order
        sorted_events = sorted(events, key=lambda e: e.order)

        # Check all pairs
        K = len(sorted_events)
        correct_pairs = 0
        total_pairs = 0
        pair_results = {}

        for (idx_a, event_a), (idx_b, event_b) in combinations(enumerate(sorted_events), 2):
            # event_a should happen before event_b (based on order)
            question = (
                f"These are representative frames sampled from a video (in chronological order). "
                f"Consider these two events:\n"
                f"  Event A: {event_a.description}\n"
                f"  Event B: {event_b.description}\n\n"
                f"Based on the visual evidence, does Event A happen BEFORE Event B in this video?"
            )

            is_correct_order = vlm.query_yes_no(question, sample_images)
            pair_key = f"{event_a.description} -> {event_b.description}"
            pair_results[pair_key] = is_correct_order

            if is_correct_order:
                correct_pairs += 1
            total_pairs += 1

        # InterOrder = 2K_s / (K × (K - 1))
        denominator = K * (K - 1)
        if denominator == 0:
            score = 1.0
        else:
            score = (2 * correct_pairs) / denominator

        return MetricResult(
            name=self.name,
            score=np.clip(score, 0.0, 1.0),
            raw_score=score,
            diagnostics={
                "correct_pairs": correct_pairs,
                "total_pairs": total_pairs,
                "K": K,
                "pair_results": pair_results,
            },
        )
