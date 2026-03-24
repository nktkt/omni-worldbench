"""Tests for quality metrics."""

import numpy as np

from omni_worldbench.metrics.quality.imaging_quality import ImagingQuality
from omni_worldbench.metrics.quality.temporal_flicker import TemporalFlicker
from omni_worldbench.metrics.quality.dynamic_degree import DynamicDegree
from omni_worldbench.metrics.quality.motion_smoothness import MotionSmoothness
from omni_worldbench.suite.schema import PromptSpec
from omni_worldbench.types import ExtractionResult, VideoInfo


def _make_info():
    from pathlib import Path
    return VideoInfo(path=Path("/tmp/t.mp4"), width=64, height=64, fps=24, num_frames=16, duration=0.67)


def _make_prompt():
    return PromptSpec(prompt_id="t", text="A ball rolls.")


class TestImagingQuality:
    def test_returns_score_in_range(self, dynamic_frames):
        metric = ImagingQuality()
        result = metric.compute(dynamic_frames, _make_prompt(), _make_info())
        assert 0.0 <= result.score <= 1.0
        assert result.name == "imaging_quality"

    def test_empty_frames(self):
        frames = np.zeros((0, 64, 64, 3), dtype=np.uint8)
        metric = ImagingQuality()
        result = metric.compute(frames, _make_prompt(), _make_info())
        assert result.score == 0.0


class TestTemporalFlicker:
    def test_static_video_low_flicker(self, static_frames):
        metric = TemporalFlicker()
        result = metric.compute(static_frames, _make_prompt(), _make_info())
        # Static video should have minimal flicker -> high score
        assert result.score > 0.9

    def test_dynamic_video(self, dynamic_frames):
        metric = TemporalFlicker()
        result = metric.compute(dynamic_frames, _make_prompt(), _make_info())
        assert 0.0 <= result.score <= 1.0

    def test_single_frame(self):
        frames = np.random.randint(0, 255, (1, 64, 64, 3), dtype=np.uint8)
        metric = TemporalFlicker()
        result = metric.compute(frames, _make_prompt(), _make_info())
        assert result.score == 1.0


class TestDynamicDegree:
    def test_static_video_low_dynamic(self, static_frames):
        metric = DynamicDegree()
        result = metric.compute(static_frames, _make_prompt(), _make_info())
        # Static video -> low dynamic degree
        assert result.score < 0.3

    def test_dynamic_video(self, dynamic_frames):
        metric = DynamicDegree()
        result = metric.compute(dynamic_frames, _make_prompt(), _make_info())
        # Moving object -> higher dynamic degree
        assert result.score > 0.0


class TestMotionSmoothness:
    def test_with_extraction(self, dynamic_frames, sample_extraction):
        metric = MotionSmoothness()
        result = metric.compute(
            dynamic_frames, _make_prompt(), _make_info(), sample_extraction
        )
        assert 0.0 <= result.score <= 1.0

    def test_without_extraction(self, dynamic_frames):
        metric = MotionSmoothness()
        result = metric.compute(dynamic_frames, _make_prompt(), _make_info())
        assert result.score == 0.5  # fallback score
