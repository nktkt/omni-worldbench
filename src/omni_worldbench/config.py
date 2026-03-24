"""Configuration models using Pydantic."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field


class OpticalFlowConfig(BaseModel):
    model: str = "raft_large"
    num_iterations: int = 20


class EntityTrackingConfig(BaseModel):
    grounding_dino_model: str = "IDEA-Research/grounding-dino-base"
    sam_model: str = "facebook/sam2-hiera-large"
    box_threshold: float = 0.3
    text_threshold: float = 0.25


class ExtractionConfig(BaseModel):
    device: str = "cuda"
    dtype: str = "float16"
    cache_dir: Path = Path.home() / ".cache" / "omni_worldbench" / "extractions"
    optical_flow: OpticalFlowConfig = Field(default_factory=OpticalFlowConfig)
    entity_tracking: EntityTrackingConfig = Field(default_factory=EntityTrackingConfig)


class InterStabLConfig(BaseModel):
    min_gap: int = 8
    flow_threshold: float = 0.5
    clip_model: str = "openai/clip-vit-large-patch14"


class InterStabNConfig(BaseModel):
    beta: float = 0.05


class MetricConfig(BaseModel):
    dimensions: list[str] = Field(
        default_factory=lambda: ["quality", "controllability", "interaction", "agentic"]
    )
    interstab_l: InterStabLConfig = Field(default_factory=InterStabLConfig)
    interstab_n: InterStabNConfig = Field(default_factory=InterStabNConfig)


class VLMConfig(BaseModel):
    type: str = "mock"
    model: str = "gpt-4o"
    api_key_env: str = "OPENAI_API_KEY"
    max_retries: int = 3
    timeout: int = 60
    temperature: float = 0.0


class EvalConfig(BaseModel):
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    metrics: MetricConfig = Field(default_factory=MetricConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    output_dir: Path = Path("./results")
    num_workers: int = 4
    num_frames: int = 16
    batch_size: int = 8

    @classmethod
    def from_yaml(cls, path: str | Path) -> EvalConfig:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.model_dump(mode="json"), f, default_flow_style=False)
