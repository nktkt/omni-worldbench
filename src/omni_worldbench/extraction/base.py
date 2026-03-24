"""Base extractor class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np

from omni_worldbench.config import EvalConfig
from omni_worldbench.suite.schema import PromptSpec
from omni_worldbench.types import VideoInfo


class Extractor(ABC):
    """Abstract base class for structured information extractors."""

    name: str = ""

    def __init__(self, config: Optional[EvalConfig] = None):
        self.config = config
        self._model = None

    @abstractmethod
    def extract(
        self,
        frames: np.ndarray,
        video_info: VideoInfo,
        prompt: Optional[PromptSpec] = None,
    ) -> dict[str, Any]:
        """Extract structured information from video frames.

        Args:
            frames: Video frames (T, H, W, C) in RGB uint8.
            video_info: Video metadata.
            prompt: Optional prompt for entity-aware extraction.

        Returns:
            Dictionary of extracted information.
        """
        ...
