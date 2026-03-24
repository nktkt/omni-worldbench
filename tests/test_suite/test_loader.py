"""Tests for prompt suite loader."""

import json
from pathlib import Path

from omni_worldbench.suite.loader import PromptSuiteLoader
from omni_worldbench.types import InteractionLevel, SceneType


def test_load_from_json(tmp_path: Path):
    prompts = [
        {"prompt_id": "p1", "text": "A cat sits.", "scene_type": "general"},
        {"prompt_id": "p2", "text": "A car drives.", "scene_type": "autonomous_driving"},
    ]
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps(prompts))

    loader = PromptSuiteLoader.from_json(path)
    assert len(loader) == 2
    assert loader[0].prompt_id == "p1"
    assert loader[1].scene_type == SceneType.AUTONOMOUS_DRIVING


def test_filter_by_scene_type(tmp_path: Path):
    prompts = [
        {"prompt_id": "p1", "text": "A cat sits.", "scene_type": "general"},
        {"prompt_id": "p2", "text": "A car drives.", "scene_type": "autonomous_driving"},
        {"prompt_id": "p3", "text": "A robot picks up.", "scene_type": "robotics"},
    ]
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps(prompts))

    loader = PromptSuiteLoader.from_json(path)
    filtered = loader.filter(scene_types=[SceneType.GENERAL])
    assert len(filtered) == 1
    assert filtered[0].prompt_id == "p1"


def test_filter_by_interaction_level(tmp_path: Path):
    prompts = [
        {"prompt_id": "p1", "text": "Light reflects.", "interaction_level": "L1_intra_object"},
        {"prompt_id": "p2", "text": "Ball hits glass.", "interaction_level": "L2_inter_object"},
    ]
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps(prompts))

    loader = PromptSuiteLoader.from_json(path)
    filtered = loader.filter(interaction_levels=[InteractionLevel.L2_INTER_OBJECT])
    assert len(filtered) == 1
    assert filtered[0].prompt_id == "p2"


def test_load_from_jsonl(tmp_path: Path):
    path = tmp_path / "prompts.jsonl"
    lines = [
        json.dumps({"prompt_id": "p1", "text": "Test 1."}),
        json.dumps({"prompt_id": "p2", "text": "Test 2."}),
    ]
    path.write_text("\n".join(lines))

    loader = PromptSuiteLoader.from_jsonl(path)
    assert len(loader) == 2
