"""Tests for configuration."""

from pathlib import Path

from omni_worldbench.config import EvalConfig


def test_default_config():
    config = EvalConfig()
    assert config.extraction.device == "cuda"
    assert config.vlm.type == "mock"
    assert "quality" in config.metrics.dimensions
    assert config.num_frames == 16


def test_config_yaml_roundtrip(tmp_path: Path):
    config = EvalConfig()
    config.extraction.device = "cpu"
    config.vlm.type = "openai"

    yaml_path = tmp_path / "config.yaml"
    config.to_yaml(yaml_path)

    loaded = EvalConfig.from_yaml(yaml_path)
    assert loaded.extraction.device == "cpu"
    assert loaded.vlm.type == "openai"
