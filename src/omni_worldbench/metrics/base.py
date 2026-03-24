"""Base class for all metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, Optional

from omni_worldbench.types import ExtractionResult, MetricResult

if TYPE_CHECKING:
    import numpy as np
    from PIL import Image

    from omni_worldbench.backends.base import VLMBackend
    from omni_worldbench.config import EvalConfig
    from omni_worldbench.suite.schema import PromptSpec
    from omni_worldbench.types import VideoInfo


class MetricBase(ABC):
    """Abstract base class for evaluation metrics."""

    name: ClassVar[str] = ""
    dimension: ClassVar[str] = ""
    requires_extraction: ClassVar[set[str]] = set()
    requires_vlm: ClassVar[bool] = False

    def __init__(self, config: Optional[EvalConfig] = None):
        self.config = config

    @abstractmethod
    def compute(
        self,
        frames: np.ndarray,
        prompt: PromptSpec,
        video_info: VideoInfo,
        extraction: Optional[ExtractionResult] = None,
        vlm: Optional[VLMBackend] = None,
    ) -> MetricResult:
        """Compute the metric on a video.

        Args:
            frames: Video frames as numpy array (T, H, W, C) in RGB uint8.
            prompt: The evaluation prompt specification.
            video_info: Video metadata (path, resolution, fps, etc.).
            extraction: Pre-extracted structured information (optical flow, masks, etc.).
            vlm: VLM backend for metrics that require language model queries.

        Returns:
            MetricResult with score in [0, 1].
        """
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, dimension={self.dimension!r})"
