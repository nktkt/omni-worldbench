"""Prompt suite loading and filtering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Sequence

from omni_worldbench.suite.schema import PromptSpec
from omni_worldbench.types import InteractionLevel, SceneType


class PromptSuiteLoader:
    """Loads and filters evaluation prompts."""

    def __init__(self, prompts: list[PromptSpec] | None = None):
        self._prompts: list[PromptSpec] = prompts or []

    @classmethod
    def from_json(cls, path: str | Path) -> PromptSuiteLoader:
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        prompts = [PromptSpec(**item) for item in data]
        return cls(prompts)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> PromptSuiteLoader:
        path = Path(path)
        prompts = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    prompts.append(PromptSpec(**json.loads(line)))
        return cls(prompts)

    def filter(
        self,
        scene_types: Sequence[SceneType] | None = None,
        interaction_levels: Sequence[InteractionLevel] | None = None,
        prompt_ids: Sequence[str] | None = None,
    ) -> PromptSuiteLoader:
        filtered = self._prompts
        if scene_types is not None:
            scene_set = set(scene_types)
            filtered = [p for p in filtered if p.scene_type in scene_set]
        if interaction_levels is not None:
            level_set = set(interaction_levels)
            filtered = [p for p in filtered if p.interaction_level in level_set]
        if prompt_ids is not None:
            id_set = set(prompt_ids)
            filtered = [p for p in filtered if p.prompt_id in id_set]
        return PromptSuiteLoader(filtered)

    def __len__(self) -> int:
        return len(self._prompts)

    def __iter__(self) -> Iterator[PromptSpec]:
        return iter(self._prompts)

    def __getitem__(self, idx: int) -> PromptSpec:
        return self._prompts[idx]

    @property
    def prompts(self) -> list[PromptSpec]:
        return list(self._prompts)
