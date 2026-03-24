"""Prompt specification data models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from omni_worldbench.types import (
    CameraTrajectory,
    EntitySpec,
    EventSpec,
    InteractionLevel,
    SceneType,
)


class PromptSpec(BaseModel):
    """A single evaluation prompt in the Omni-WorldSuite."""

    prompt_id: str
    text: str
    scene_type: SceneType = SceneType.GENERAL
    interaction_level: InteractionLevel = InteractionLevel.L1_INTRA_OBJECT
    initial_frame_path: Optional[Path] = None
    camera_trajectory: Optional[CameraTrajectory] = None
    entities: list[EntitySpec] = Field(default_factory=list)
    events: list[EventSpec] = Field(default_factory=list)
    interaction_metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"arbitrary_types_allowed": True}
