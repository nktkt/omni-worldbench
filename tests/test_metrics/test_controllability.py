"""Tests for controllability metrics."""

import numpy as np

from omni_worldbench.backends.mock import MockVLMBackend
from omni_worldbench.metrics.controllability.object_control import ObjectControl
from omni_worldbench.metrics.controllability.scene_transition import SceneTransition
from omni_worldbench.suite.schema import PromptSpec
from omni_worldbench.types import EntitySpec, VideoInfo


def _make_info():
    from pathlib import Path
    return VideoInfo(path=Path("/tmp/t.mp4"), width=64, height=64, fps=24, num_frames=16, duration=0.67)


class TestObjectControl:
    def test_all_present(self, dynamic_frames):
        vlm = MockVLMBackend(default_response="yes")
        prompt = PromptSpec(
            prompt_id="t", text="test",
            entities=[EntitySpec(name="ball"), EntitySpec(name="glass")],
        )

        metric = ObjectControl()
        result = metric.compute(dynamic_frames, prompt, _make_info(), vlm=vlm)
        assert result.score == 1.0

    def test_none_present(self, dynamic_frames):
        vlm = MockVLMBackend(default_response="no")
        prompt = PromptSpec(
            prompt_id="t", text="test",
            entities=[EntitySpec(name="ball"), EntitySpec(name="glass")],
        )

        metric = ObjectControl()
        result = metric.compute(dynamic_frames, prompt, _make_info(), vlm=vlm)
        assert result.score == 0.0

    def test_no_entities(self, dynamic_frames):
        prompt = PromptSpec(prompt_id="t", text="test")
        metric = ObjectControl()
        result = metric.compute(dynamic_frames, prompt, _make_info())
        assert result.score == 1.0


class TestSceneTransition:
    def test_single_scene(self, static_frames):
        info = _make_info()
        metric = SceneTransition()
        result = metric.compute(static_frames, PromptSpec(prompt_id="t", text="t"), info)
        assert result.score == 1.0

    def test_detects_scene_cut(self):
        """Frames with abrupt color change should detect a scene cut."""
        frames = np.zeros((24, 64, 64, 3), dtype=np.uint8)
        frames[:12, :, :, 0] = 200  # Red first half
        frames[12:, :, :, 2] = 200  # Blue second half

        metric = SceneTransition()
        info = _make_info()
        result = metric.compute(frames, PromptSpec(prompt_id="t", text="t"), info)
        assert result.score == 0.0  # multiple scenes detected
