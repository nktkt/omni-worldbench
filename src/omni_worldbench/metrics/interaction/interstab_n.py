"""InterStab-N: Non-target region stability metric."""

from __future__ import annotations

from typing import Optional

import numpy as np

from omni_worldbench.constants import INTERSTAB_N_BETA
from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.registry import register_metric
from omni_worldbench.types import ExtractionResult, MetricResult, VideoInfo


@register_metric("interstab_n", dimension="interaction")
class InterStabN(MetricBase):
    """Non-target region stability.

    Measures how stable non-interacting regions remain during interaction.

    E_non(s) = (1/T) * Σ_t (1/|N|) * Σ_{x∈N} ||Flow_t(x)||
    InterStab_N(s) = exp(-E_non(s) / (β × min(H, W)))

    Where N is the set of non-target pixels (not belonging to any interacting entity).
    """

    requires_extraction: set[str] = {"optical_flow", "entity_masks"}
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
            return MetricResult(
                name=self.name, score=0.5,
                diagnostics={"error": "no_optical_flow"},
            )

        flow_mag = extraction.flow_magnitudes  # (T-1, H, W)
        T_minus_1, H, W = flow_mag.shape

        if T_minus_1 == 0:
            return MetricResult(name=self.name, score=1.0)

        beta = INTERSTAB_N_BETA
        if self.config:
            beta = self.config.metrics.interstab_n.beta

        # Build non-target mask
        # If entity masks are available, non-target = ~(union of all entity masks)
        # Otherwise, use entire frame
        if extraction.entity_masks and len(extraction.entity_masks) > 0:
            # Union of all entity masks across T frames, take T-1 for flow alignment
            all_masks = list(extraction.entity_masks.values())
            # Each mask is (T, H, W), we need (T-1, H, W) aligned with flow
            union_mask = np.zeros((T_minus_1, H, W), dtype=bool)
            for mask in all_masks:
                # Align mask with flow: use mask[:T-1] (flow is between frame t and t+1)
                mask_aligned = mask[:T_minus_1]
                if mask_aligned.shape[1:] != (H, W):
                    # Resize if needed
                    import cv2
                    resized = np.stack([
                        cv2.resize(m.astype(np.uint8), (W, H)) > 0
                        for m in mask_aligned
                    ])
                    mask_aligned = resized
                union_mask = union_mask | mask_aligned

            non_target_mask = ~union_mask  # (T-1, H, W)
        else:
            # No entity masks: all pixels are "non-target"
            non_target_mask = np.ones((T_minus_1, H, W), dtype=bool)

        # Compute E_non
        # For each frame t, average flow magnitude on non-target pixels
        e_non_per_frame = []
        for t in range(T_minus_1):
            non_target_pixels = non_target_mask[t]
            n_pixels = np.sum(non_target_pixels)
            if n_pixels == 0:
                e_non_per_frame.append(0.0)
                continue
            flow_on_non_target = flow_mag[t][non_target_pixels]
            e_non_per_frame.append(float(np.mean(flow_on_non_target)))

        e_non = float(np.mean(e_non_per_frame))

        # InterStab_N = exp(-E_non / (β × min(H, W)))
        min_dim = min(H, W)
        denominator = beta * min_dim
        if denominator < 1e-6:
            denominator = 1e-6

        score = float(np.exp(-e_non / denominator))

        return MetricResult(
            name=self.name,
            score=np.clip(score, 0.0, 1.0),
            raw_score=e_non,
            per_frame=np.array(e_non_per_frame, dtype=np.float32),
            diagnostics={
                "e_non": e_non,
                "beta": beta,
                "min_dim": min_dim,
                "has_entity_masks": extraction.entity_masks is not None
                and len(extraction.entity_masks) > 0,
            },
        )
