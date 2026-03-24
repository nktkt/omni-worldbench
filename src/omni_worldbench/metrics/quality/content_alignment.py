"""Content alignment metric using CLIP text-image similarity."""

from __future__ import annotations

import threading
from typing import Optional

import numpy as np

from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.registry import register_metric
from omni_worldbench.types import ExtractionResult, MetricResult, VideoInfo

# Thread-safe CLIP model singleton
_clip_lock = threading.Lock()
_clip_state: dict = {"model": None, "processor": None, "device": "cpu"}


def _load_clip_model(config=None):
    """Load CLIP model in a thread-safe manner."""
    if _clip_state["model"] is not None:
        return

    with _clip_lock:
        # Double-check after acquiring lock
        if _clip_state["model"] is not None:
            return

        import torch
        from transformers import CLIPModel, CLIPProcessor

        model_name = "openai/clip-vit-large-patch14"
        if config and config.metrics.interstab_l.clip_model:
            model_name = config.metrics.interstab_l.clip_model

        device = "cpu"
        if config:
            device = config.extraction.device
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"

        _clip_state["model"] = CLIPModel.from_pretrained(model_name).to(device).eval()
        _clip_state["processor"] = CLIPProcessor.from_pretrained(model_name)
        _clip_state["device"] = device


@register_metric("content_alignment", dimension="quality")
class ContentAlignment(MetricBase):
    """Measures alignment between text prompt and video content via CLIP similarity.

    Similar to WorldScore's content alignment approach.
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
        try:
            _load_clip_model(self.config)
        except (ImportError, OSError):
            return MetricResult(
                name=self.name, score=0.5,
                diagnostics={"error": "CLIP not available, install transformers[torch]"},
            )

        import torch
        from PIL import Image

        T = frames.shape[0]
        if T == 0:
            return MetricResult(name=self.name, score=0.0)

        model = _clip_state["model"]
        processor = _clip_state["processor"]
        device = _clip_state["device"]

        indices = np.linspace(0, T - 1, min(T, 8), dtype=int)
        sampled = [Image.fromarray(frames[i]) for i in indices]

        text = prompt.text

        with torch.no_grad():
            text_inputs = processor(text=[text], return_tensors="pt", padding=True)
            text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
            text_emb = model.get_text_features(**text_inputs)
            text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)

            similarities = []
            for img in sampled:
                img_inputs = processor(images=img, return_tensors="pt")
                img_inputs = {k: v.to(device) for k, v in img_inputs.items()}
                img_emb = model.get_image_features(**img_inputs)
                img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
                sim = (text_emb @ img_emb.T).item()
                similarities.append(sim)

        per_frame = np.array(similarities, dtype=np.float32)
        raw_score = float(np.mean(per_frame))
        score = np.clip((raw_score - 0.15) / 0.25, 0.0, 1.0)

        return MetricResult(
            name=self.name,
            score=float(score),
            raw_score=raw_score,
            per_frame=per_frame,
            diagnostics={"mean_clip_similarity": raw_score},
        )
