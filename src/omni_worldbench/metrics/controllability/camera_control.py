"""Camera control evaluation metric."""

from __future__ import annotations

from typing import Optional

import numpy as np

from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.registry import register_metric
from omni_worldbench.types import ExtractionResult, MetricResult, VideoInfo


@register_metric("camera_control", dimension="controllability")
class CameraControl(MetricBase):
    """Measures how well the generated video follows the specified camera trajectory.

    Compares estimated camera motion (from extraction) against the specified
    camera trajectory in the prompt using correlation analysis.
    Based on WorldScore's camera control evaluation approach.
    """

    requires_extraction: set[str] = {"optical_flow"}
    requires_vlm = False

    def compute(
        self,
        frames: np.ndarray,
        prompt,
        video_info: VideoInfo,
        extraction: Optional[ExtractionResult] = None,
        vlm=None,
    ) -> MetricResult:
        if prompt.camera_trajectory is None:
            return MetricResult(
                name=self.name, score=1.0,
                diagnostics={"note": "no_camera_trajectory_specified"},
            )

        if extraction is None:
            return MetricResult(name=self.name, score=0.5, diagnostics={"error": "no_extraction"})

        cam_traj = prompt.camera_trajectory
        translation = extraction.camera_translation  # (T-1, 2) or None
        rotation = extraction.camera_rotation  # (T-1,) or None

        scores = []

        # Evaluate translation direction consistency
        if translation is not None and translation.shape[0] > 0:
            t_score = self._evaluate_translation(translation, cam_traj)
            scores.append(t_score)

        # Evaluate rotation consistency
        if rotation is not None and rotation.shape[0] > 0:
            r_score = self._evaluate_rotation(rotation, cam_traj)
            scores.append(r_score)

        if not scores:
            return MetricResult(name=self.name, score=0.5)

        score = float(np.mean(scores))

        return MetricResult(
            name=self.name,
            score=np.clip(score, 0.0, 1.0),
            raw_score=score,
            diagnostics={
                "translation_score": scores[0] if len(scores) > 0 else None,
                "rotation_score": scores[1] if len(scores) > 1 else None,
                "camera_type": cam_traj.motion_type,
            },
        )

    def _evaluate_translation(self, translation: np.ndarray, cam_traj) -> float:
        """Evaluate translation consistency with expected camera motion."""
        motion_type = cam_traj.motion_type.lower()
        direction = (cam_traj.direction or "").lower()

        # Expected dominant axis and sign
        if motion_type in ("pan", "dolly", "truck"):
            if direction in ("left", "right"):
                axis = 0  # horizontal
                expected_sign = 1.0 if direction == "right" else -1.0
            elif direction in ("up", "down"):
                axis = 1  # vertical
                expected_sign = 1.0 if direction == "down" else -1.0
            else:
                # Just check that there is consistent motion
                mean_motion = np.mean(np.abs(translation), axis=0)
                return float(min(np.max(mean_motion) / 2.0, 1.0))

            # Check consistency of motion direction
            motion_along_axis = translation[:, axis]
            if np.std(motion_along_axis) < 1e-6:
                return 0.5

            # Fraction of frames with correct direction
            correct = np.sum(np.sign(motion_along_axis) == expected_sign)
            consistency = correct / len(motion_along_axis)
            return float(consistency)

        elif motion_type == "static":
            # Low translation = good
            mean_mag = np.mean(np.sqrt(np.sum(translation ** 2, axis=1)))
            return float(max(0.0, 1.0 - mean_mag / 5.0))

        # Default: check that translation is non-trivial
        mean_mag = np.mean(np.sqrt(np.sum(translation ** 2, axis=1)))
        return float(min(mean_mag / 2.0, 1.0))

    def _evaluate_rotation(self, rotation: np.ndarray, cam_traj) -> float:
        """Evaluate rotation consistency."""
        motion_type = cam_traj.motion_type.lower()

        if motion_type in ("orbit", "tilt"):
            # Expect consistent rotation
            mean_rot = float(np.mean(np.abs(rotation)))
            std_rot = float(np.std(rotation))
            if mean_rot < 1e-6:
                return 0.0  # no rotation detected when rotation was expected
            consistency = 1.0 - std_rot / mean_rot
            return float(np.clip(consistency, 0.0, 1.0))
        elif motion_type == "static":
            # Low rotation = good
            mean_rot = float(np.mean(rotation))
            return float(max(0.0, 1.0 - mean_rot / 2.0))

        return 0.5  # neutral for unspecified rotation
