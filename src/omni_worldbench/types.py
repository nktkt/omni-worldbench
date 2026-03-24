"""Core data types for Omni-WorldBench."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import numpy as np


class SceneType(str, Enum):
    GENERAL = "general"
    AUTONOMOUS_DRIVING = "autonomous_driving"
    ROBOTICS = "robotics"
    GAME = "game"


class InteractionLevel(str, Enum):
    L1_INTRA_OBJECT = "L1_intra_object"
    L2_INTER_OBJECT = "L2_inter_object"
    L3_ENVIRONMENT = "L3_environment"


class Dimension(str, Enum):
    QUALITY = "quality"
    CONTROLLABILITY = "controllability"
    INTERACTION = "interaction"
    AGENTIC = "agentic"


@dataclass
class CameraTrajectory:
    """Camera motion specification."""

    motion_type: str  # pan, tilt, zoom, dolly, orbit, static
    direction: Optional[str] = None  # left, right, up, down, in, out
    magnitude: float = 1.0  # relative magnitude
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class EntitySpec:
    """Specification for an expected entity in the scene."""

    name: str
    expected_actions: list[str] = field(default_factory=list)
    bbox: Optional[tuple[float, float, float, float]] = None  # x1, y1, x2, y2 (normalized)


@dataclass
class EventSpec:
    """Specification for an expected interaction event."""

    description: str
    order: int  # temporal ordering index
    involved_entities: list[str] = field(default_factory=list)
    expected_outcome: Optional[str] = None


@dataclass
class VideoInfo:
    """Metadata about a video file."""

    path: Path
    width: int
    height: int
    fps: float
    num_frames: int
    duration: float  # seconds


@dataclass
class ExtractionResult:
    """Container for pre-extracted structured information."""

    optical_flow: Optional[np.ndarray] = None  # (T-1, 2, H, W)
    flow_magnitudes: Optional[np.ndarray] = None  # (T-1, H, W)
    entity_masks: Optional[dict[str, np.ndarray]] = None  # name -> (T, H, W) bool
    camera_translation: Optional[np.ndarray] = None  # (T-1, 2)
    camera_rotation: Optional[np.ndarray] = None  # (T-1,)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MetricResult:
    """Result from a single metric computation."""

    name: str
    score: float  # primary score in [0, 1]
    raw_score: Optional[float] = None  # before normalization
    per_frame: Optional[np.ndarray] = None  # per-frame breakdown
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class DimensionResult:
    """Aggregated result for one evaluation dimension."""

    dimension: Dimension
    score: float
    metric_results: dict[str, MetricResult] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    """Complete evaluation result for one video."""

    video_path: Path
    prompt_id: str
    dimensions: dict[str, DimensionResult] = field(default_factory=dict)
    agentic_score: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def composite_score(self) -> float:
        if self.agentic_score is not None:
            return self.agentic_score
        scores = [d.score for d in self.dimensions.values() if d.score is not None]
        return float(np.mean(scores)) if scores else 0.0
