"""Tests for the evaluation pipeline."""

import numpy as np

from omni_worldbench.config import EvalConfig
from omni_worldbench.pipeline.evaluator import OmniWorldBenchEvaluator
from omni_worldbench.suite.schema import PromptSpec
from omni_worldbench.types import EntitySpec, EventSpec


def test_evaluate_video(tmp_video_dynamic):
    """End-to-end test: evaluate a dynamic video."""
    config = EvalConfig()
    config.extraction.device = "cpu"
    config.vlm.type = "mock"
    # Only use quality + controllability for speed (no CLIP needed)
    config.metrics.dimensions = ["quality", "controllability"]
    config.num_frames = 8

    prompt = PromptSpec(
        prompt_id="test",
        text="A white rectangle moves across the screen.",
    )

    evaluator = OmniWorldBenchEvaluator(config)
    result = evaluator.evaluate_video(tmp_video_dynamic, prompt)

    assert result.prompt_id == "test"
    assert 0.0 <= result.composite_score <= 1.0
    assert "quality" in result.dimensions
    assert "controllability" in result.dimensions


def test_evaluate_with_interaction_metrics(tmp_video_dynamic):
    """Test with interaction metrics using mock VLM."""
    config = EvalConfig()
    config.extraction.device = "cpu"
    config.vlm.type = "mock"
    config.metrics.dimensions = ["interaction"]
    config.num_frames = 8

    prompt = PromptSpec(
        prompt_id="test",
        text="A ball rolls and hits a glass.",
        entities=[EntitySpec(name="ball")],
        events=[
            EventSpec(description="ball rolls", order=1, expected_outcome="ball moves"),
            EventSpec(description="ball hits glass", order=2, expected_outcome="glass falls"),
        ],
    )

    evaluator = OmniWorldBenchEvaluator(config)
    result = evaluator.evaluate_video(tmp_video_dynamic, prompt)

    assert "interaction" in result.dimensions
    interaction = result.dimensions["interaction"]
    assert 0.0 <= interaction.score <= 1.0


def test_evaluate_batch(tmp_video_dynamic, tmp_video_static):
    """Test batch evaluation."""
    config = EvalConfig()
    config.extraction.device = "cpu"
    config.vlm.type = "mock"
    config.metrics.dimensions = ["quality"]
    config.num_frames = 8

    pairs = [
        (tmp_video_dynamic, PromptSpec(prompt_id="p1", text="Moving rectangle.")),
        (tmp_video_static, PromptSpec(prompt_id="p2", text="Static scene.")),
    ]

    evaluator = OmniWorldBenchEvaluator(config)
    results = evaluator.evaluate_batch(pairs)

    assert len(results) == 2
    assert results[0].prompt_id == "p1"
    assert results[1].prompt_id == "p2"
