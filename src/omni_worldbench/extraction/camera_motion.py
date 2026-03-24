"""Camera motion estimation from optical flow."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from omni_worldbench.config import EvalConfig
from omni_worldbench.extraction.base import Extractor
from omni_worldbench.suite.schema import PromptSpec
from omni_worldbench.types import VideoInfo


class CameraMotionExtractor(Extractor):
    """Estimate relative camera motion from optical flow statistics."""

    name = "camera_motion"

    def extract(
        self,
        frames: np.ndarray,
        video_info: VideoInfo,
        prompt: Optional[PromptSpec] = None,
        optical_flow: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Estimate camera translation and rotation from optical flow.

        Args:
            frames: Video frames (T, H, W, C).
            video_info: Video metadata.
            prompt: Optional prompt spec.
            optical_flow: Pre-computed optical flow (T-1, 2, H, W). If None, computes simple flow.

        Returns dict with:
            - camera_translation: (T-1, 2) mean flow per frame pair (proxy for translation)
            - camera_rotation: (T-1,) flow curl magnitude (proxy for rotation)
        """
        if optical_flow is None:
            from omni_worldbench.extraction.optical_flow import SimpleOpticalFlowExtractor
            extractor = SimpleOpticalFlowExtractor(self.config)
            result = extractor.extract(frames, video_info, prompt)
            optical_flow = result["optical_flow"]

        if optical_flow.shape[0] == 0:
            return {
                "camera_translation": np.zeros((0, 2), dtype=np.float32),
                "camera_rotation": np.zeros((0,), dtype=np.float32),
            }

        T_minus_1 = optical_flow.shape[0]

        # Translation: mean flow vector per frame pair
        translation = np.mean(optical_flow, axis=(2, 3))  # (T-1, 2)

        # Rotation: approximate via curl of flow field
        # curl = du/dy - dv/dx
        rotation = np.zeros(T_minus_1, dtype=np.float32)
        for t in range(T_minus_1):
            u = optical_flow[t, 0]  # (H, W)
            v = optical_flow[t, 1]  # (H, W)
            du_dy = np.gradient(u, axis=0)
            dv_dx = np.gradient(v, axis=1)
            curl = du_dy - dv_dx
            rotation[t] = np.mean(np.abs(curl))

        return {
            "camera_translation": translation.astype(np.float32),
            "camera_rotation": rotation,
        }
