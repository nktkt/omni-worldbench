"""InterStab-L: Long-term interaction stability metric."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

from omni_worldbench.constants import INTERSTAB_L_FLOW_THRESHOLD, INTERSTAB_L_MIN_GAP
from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.metrics.quality.content_alignment import _clip_state, _load_clip_model
from omni_worldbench.registry import register_metric
from omni_worldbench.types import ExtractionResult, MetricResult, VideoInfo


@register_metric("interstab_l", dimension="interaction")
class InterStabL(MetricBase):
    """Long-term stability of interaction effects.

    Measures continuity of visual content across temporally distant frame pairs:
        s(i,j) = 0.5 * [SSIM_gray(I_i, I_j) + cos(φ(I_i), φ(I_j))]

    Where φ is CLIP image encoder for high-level semantic similarity.
    Includes dynamic gating to avoid rewarding trivially static videos.
    """

    requires_extraction: set[str] = {"optical_flow"}
    requires_vlm = False

    def _clip_similarity(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """Compute CLIP cosine similarity between two images."""
        model = _clip_state["model"]
        if model is None:
            return 0.5  # neutral fallback

        import torch
        from PIL import Image

        processor = _clip_state["processor"]
        device = _clip_state["device"]

        pil1 = Image.fromarray(img1)
        pil2 = Image.fromarray(img2)

        with torch.no_grad():
            inputs1 = processor(images=pil1, return_tensors="pt")
            inputs2 = processor(images=pil2, return_tensors="pt")
            inputs1 = {k: v.to(device) for k, v in inputs1.items()}
            inputs2 = {k: v.to(device) for k, v in inputs2.items()}

            emb1 = model.get_image_features(**inputs1)
            emb2 = model.get_image_features(**inputs2)

            emb1 = emb1 / emb1.norm(dim=-1, keepdim=True)
            emb2 = emb2 / emb2.norm(dim=-1, keepdim=True)

            cos_sim = (emb1 @ emb2.T).item()

        return float(cos_sim)

    def compute(
        self,
        frames: np.ndarray,
        prompt,
        video_info: VideoInfo,
        extraction: Optional[ExtractionResult] = None,
        vlm=None,
    ) -> MetricResult:
        T = frames.shape[0]

        min_gap = INTERSTAB_L_MIN_GAP
        if self.config:
            min_gap = self.config.metrics.interstab_l.min_gap

        if T < min_gap + 1:
            return MetricResult(name=self.name, score=1.0, diagnostics={"note": "video_too_short"})

        # Dynamic gating: check if video is static
        flow_threshold = INTERSTAB_L_FLOW_THRESHOLD
        if self.config:
            flow_threshold = self.config.metrics.interstab_l.flow_threshold

        is_static = False
        mean_flow = 0.0
        if extraction is not None and extraction.flow_magnitudes is not None:
            mean_flow = float(np.mean(extraction.flow_magnitudes))
            if mean_flow < flow_threshold:
                is_static = True

        if is_static:
            return MetricResult(
                name=self.name,
                score=0.3,  # penalty for trivially stable static videos
                diagnostics={"note": "static_video_penalized", "mean_flow": mean_flow},
            )

        # Try loading CLIP (shared singleton with content_alignment)
        try:
            _load_clip_model(self.config)
        except (ImportError, OSError):
            pass  # will use 0.5 fallback in _clip_similarity

        # Generate long-term frame pairs with deterministic seed for reproducibility
        rng = np.random.RandomState(42)
        num_pairs = min(20, T - min_gap)
        pair_indices = []
        for _ in range(num_pairs):
            i = rng.randint(0, T - min_gap)
            remaining = max(1, T - i - min_gap)
            j = i + min_gap + rng.randint(0, remaining)
            j = min(j, T - 1)
            pair_indices.append((i, j))

        pair_scores = []
        for i, j in pair_indices:
            frame_i = frames[i]
            frame_j = frames[j]

            # SSIM on grayscale
            gray_i = cv2.cvtColor(frame_i, cv2.COLOR_RGB2GRAY)
            gray_j = cv2.cvtColor(frame_j, cv2.COLOR_RGB2GRAY)

            min_dim = min(gray_i.shape[0], gray_i.shape[1])
            win_size = min(7, min_dim if min_dim % 2 == 1 else min_dim - 1)
            win_size = max(win_size, 3)
            if min_dim < 3:
                # Image too small for SSIM, use pixel MSE fallback
                mse = np.mean((gray_i.astype(float) - gray_j.astype(float)) ** 2)
                ssim_val = max(0.0, 1.0 - mse / (255.0 ** 2))
            else:
                ssim_val = ssim(gray_i, gray_j, win_size=win_size, data_range=255)

            # CLIP cosine similarity
            clip_sim = self._clip_similarity(frame_i, frame_j)

            # Combined score: s(i,j) = 0.5 * [SSIM + cos_sim]
            s = 0.5 * (ssim_val + clip_sim)
            pair_scores.append(s)

        score = float(np.mean(pair_scores))

        return MetricResult(
            name=self.name,
            score=float(np.clip(score, 0.0, 1.0)),
            raw_score=score,
            diagnostics={
                "num_pairs": len(pair_scores),
                "mean_pair_score": float(np.mean(pair_scores)),
                "is_static": is_static,
                "clip_available": _clip_state["model"] is not None,
            },
        )
