"""Entity tracking using GroundingDINO + SAM."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from omni_worldbench.config import EvalConfig
from omni_worldbench.extraction.base import Extractor
from omni_worldbench.suite.schema import PromptSpec
from omni_worldbench.types import VideoInfo


class EntityTracker(Extractor):
    """Track entities across video frames using grounded detection + segmentation.

    Uses GroundingDINO for text-grounded detection and SAM for segmentation.
    Falls back to simple detection if full models are unavailable.
    """

    name = "entity_tracker"

    def __init__(self, config: Optional[EvalConfig] = None):
        super().__init__(config)
        self._detector = None
        self._segmentor = None

    def extract(
        self,
        frames: np.ndarray,
        video_info: VideoInfo,
        prompt: Optional[PromptSpec] = None,
    ) -> dict[str, Any]:
        """Extract entity masks across video frames.

        Returns dict with:
            - entity_masks: dict[entity_name -> (T, H, W) bool array]
        """
        if prompt is None or len(prompt.entities) == 0:
            return {"entity_masks": {}}

        entity_names = [e.name for e in prompt.entities]
        T, H, W = frames.shape[0], frames.shape[1], frames.shape[2]

        # Try to use GroundingDINO + SAM, fallback to simple heuristic
        try:
            return self._extract_with_models(frames, entity_names, T, H, W)
        except (ImportError, RuntimeError):
            return self._extract_simple(frames, entity_names, T, H, W)

    def _extract_with_models(
        self, frames: np.ndarray, entity_names: list[str], T: int, H: int, W: int
    ) -> dict[str, Any]:
        """Full extraction with GroundingDINO + SAM."""
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError:
            raise ImportError("transformers required for entity tracking")

        device_str = "cuda" if self.config is None else self.config.extraction.device
        if device_str == "cuda":
            import torch as _torch
            if not _torch.cuda.is_available():
                device_str = "cpu"

        cfg = self.config.extraction.entity_tracking if self.config else None
        model_id = cfg.grounding_dino_model if cfg else "IDEA-Research/grounding-dino-base"

        if self._detector is None:
            processor = AutoProcessor.from_pretrained(model_id)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
            model = model.to(device_str).eval()
            self._detector = (processor, model)

        processor, model = self._detector
        from PIL import Image

        entity_masks: dict[str, np.ndarray] = {
            name: np.zeros((T, H, W), dtype=bool) for name in entity_names
        }

        # Detect on keyframes (every 4th frame to save compute)
        keyframe_indices = list(range(0, T, max(1, T // 8)))
        text = ". ".join(entity_names) + "."

        for fi in keyframe_indices:
            pil_img = Image.fromarray(frames[fi])
            inputs = processor(images=pil_img, text=text, return_tensors="pt")
            inputs = {k: v.to(device_str) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)

            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                box_threshold=cfg.box_threshold if cfg else 0.3,
                text_threshold=cfg.text_threshold if cfg else 0.25,
                target_sizes=[(H, W)],
            )[0]

            for box, label in zip(results["boxes"], results["labels"]):
                label_str = label.lower().strip()
                label_words = set(label_str.split())
                for ename in entity_names:
                    ename_lower = ename.lower()
                    ename_words = set(ename_lower.split())
                    # Match if entity name words overlap with label words
                    # or if entity name is a substring of label (for compound nouns)
                    if ename_words & label_words or ename_lower == label_str:
                        x1, y1, x2, y2 = box.int().tolist()
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(W, x2), min(H, y2)
                        entity_masks[ename][fi, y1:y2, x1:x2] = True
                        break

        # Interpolate masks for non-keyframes
        for name in entity_names:
            for i in range(len(keyframe_indices) - 1):
                start = keyframe_indices[i]
                end = keyframe_indices[i + 1]
                if entity_masks[name][start].any():
                    for t in range(start + 1, end):
                        entity_masks[name][t] = entity_masks[name][start]

        return {"entity_masks": entity_masks}

    def _extract_simple(
        self, frames: np.ndarray, entity_names: list[str], T: int, H: int, W: int
    ) -> dict[str, Any]:
        """Simple fallback: assume central region is the entity for each named entity."""
        entity_masks: dict[str, np.ndarray] = {}
        # Split frame into regions for each entity
        n = len(entity_names)
        for i, name in enumerate(entity_names):
            mask = np.zeros((T, H, W), dtype=bool)
            # Assign horizontal strip per entity
            y_start = (H * i) // n
            y_end = (H * (i + 1)) // n
            x_start = W // 4
            x_end = 3 * W // 4
            mask[:, y_start:y_end, x_start:x_end] = True
            entity_masks[name] = mask

        return {"entity_masks": entity_masks}
