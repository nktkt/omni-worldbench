"""Scene transition detection metric."""

from __future__ import annotations

from typing import Optional

import numpy as np

from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.registry import register_metric
from omni_worldbench.types import ExtractionResult, MetricResult, VideoInfo


@register_metric("scene_transition", dimension="controllability")
class SceneTransition(MetricBase):
    """Detects unwanted scene transitions in generated videos.

    A well-generated video should have a single continuous scene.
    Uses PySceneDetect's ContentDetector + HSV frame difference.
    Score: 1 if single scene, 0 if multiple scenes detected.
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
        T = frames.shape[0]
        if T < 2:
            return MetricResult(name=self.name, score=1.0)

        # Method 1: PySceneDetect
        try:
            num_scenes = self._detect_with_pyscenedetect(video_info)
        except (ImportError, OSError, RuntimeError, ValueError):
            # Fallback to HSV diff method
            num_scenes = self._detect_with_hsv(frames)

        is_single_scene = num_scenes <= 1
        score = 1.0 if is_single_scene else 0.0

        return MetricResult(
            name=self.name,
            score=score,
            raw_score=float(num_scenes),
            diagnostics={"num_scenes_detected": num_scenes},
        )

    def _detect_with_pyscenedetect(self, video_info: VideoInfo) -> int:
        """Use PySceneDetect ContentDetector."""
        from scenedetect import ContentDetector, open_video, SceneManager

        video = open_video(str(video_info.path))
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=30.0))
        scene_manager.detect_scenes(video)
        scene_list = scene_manager.get_scene_list()
        return max(len(scene_list), 1)

    def _detect_with_hsv(self, frames: np.ndarray) -> int:
        """Fallback: detect scene changes via HSV histogram differences."""
        import cv2

        from omni_worldbench.constants import SCENE_TRANSITION_THRESHOLD

        transitions = 0
        for i in range(len(frames) - 1):
            hsv1 = cv2.cvtColor(frames[i], cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv2 = cv2.cvtColor(frames[i + 1], cv2.COLOR_RGB2HSV).astype(np.float32)
            diff = np.mean(np.abs(hsv1 - hsv2))
            if diff > SCENE_TRANSITION_THRESHOLD:
                transitions += 1

        return transitions + 1  # number of scenes = transitions + 1
