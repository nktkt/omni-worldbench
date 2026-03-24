"""Tests for interaction metrics."""

import numpy as np

from omni_worldbench.backends.mock import MockVLMBackend
from omni_worldbench.metrics.interaction.interstab_n import InterStabN
from omni_worldbench.metrics.interaction.intercov import InterCov
from omni_worldbench.metrics.interaction.interorder import InterOrder
from omni_worldbench.suite.schema import PromptSpec
from omni_worldbench.types import EntitySpec, EventSpec, ExtractionResult, VideoInfo


def _make_info():
    from pathlib import Path
    return VideoInfo(path=Path("/tmp/t.mp4"), width=64, height=64, fps=24, num_frames=16, duration=0.67)


class TestInterStabN:
    def test_static_non_target(self):
        """Zero flow on non-target -> score = 1.0."""
        T, H, W = 16, 64, 64
        flow_mag = np.zeros((T - 1, H, W), dtype=np.float32)
        entity_masks = {"ball": np.zeros((T, H, W), dtype=bool)}
        entity_masks["ball"][:, 20:40, 20:40] = True

        extraction = ExtractionResult(
            flow_magnitudes=flow_mag, entity_masks=entity_masks
        )
        prompt = PromptSpec(
            prompt_id="t", text="test",
            entities=[EntitySpec(name="ball")],
        )

        metric = InterStabN()
        result = metric.compute(
            np.zeros((T, H, W, 3), dtype=np.uint8), prompt, _make_info(), extraction
        )
        assert result.score == 1.0  # exp(0) = 1

    def test_high_non_target_motion(self):
        """High flow on non-target -> lower score."""
        T, H, W = 16, 64, 64
        flow_mag = np.ones((T - 1, H, W), dtype=np.float32) * 10.0
        entity_masks = {"ball": np.zeros((T, H, W), dtype=bool)}
        entity_masks["ball"][:, 20:40, 20:40] = True

        extraction = ExtractionResult(
            flow_magnitudes=flow_mag, entity_masks=entity_masks
        )
        prompt = PromptSpec(
            prompt_id="t", text="test",
            entities=[EntitySpec(name="ball")],
        )

        metric = InterStabN()
        result = metric.compute(
            np.zeros((T, H, W, 3), dtype=np.uint8), prompt, _make_info(), extraction
        )
        assert result.score < 0.5


class TestInterCov:
    def test_all_verified(self, dynamic_frames):
        vlm = MockVLMBackend(default_response="yes")
        prompt = PromptSpec(
            prompt_id="t", text="test",
            events=[
                EventSpec(description="ball rolls", order=1, expected_outcome="ball moves"),
                EventSpec(description="glass falls", order=2, expected_outcome="glass breaks"),
            ],
        )

        metric = InterCov()
        result = metric.compute(
            dynamic_frames, prompt, _make_info(), vlm=vlm
        )
        assert result.score == 1.0  # all "yes"

    def test_none_verified(self, dynamic_frames):
        vlm = MockVLMBackend(default_response="no")
        prompt = PromptSpec(
            prompt_id="t", text="test",
            events=[
                EventSpec(description="ball rolls", order=1, expected_outcome="ball moves"),
                EventSpec(description="glass falls", order=2, expected_outcome="glass breaks"),
            ],
        )

        metric = InterCov()
        result = metric.compute(
            dynamic_frames, prompt, _make_info(), vlm=vlm
        )
        assert result.score == 0.0

    def test_no_events(self, dynamic_frames):
        prompt = PromptSpec(prompt_id="t", text="test")
        metric = InterCov()
        result = metric.compute(dynamic_frames, prompt, _make_info())
        assert result.score == 1.0  # no events to verify


class TestInterOrder:
    def test_correct_order(self, dynamic_frames):
        vlm = MockVLMBackend(default_response="yes")
        prompt = PromptSpec(
            prompt_id="t", text="test",
            events=[
                EventSpec(description="event A", order=1),
                EventSpec(description="event B", order=2),
                EventSpec(description="event C", order=3),
            ],
        )

        metric = InterOrder()
        result = metric.compute(
            dynamic_frames, prompt, _make_info(), vlm=vlm
        )
        assert result.score == 1.0  # all pairs correct

    def test_wrong_order(self, dynamic_frames):
        vlm = MockVLMBackend(default_response="no")
        prompt = PromptSpec(
            prompt_id="t", text="test",
            events=[
                EventSpec(description="event A", order=1),
                EventSpec(description="event B", order=2),
            ],
        )

        metric = InterOrder()
        result = metric.compute(
            dynamic_frames, prompt, _make_info(), vlm=vlm
        )
        assert result.score == 0.0

    def test_single_event(self, dynamic_frames):
        prompt = PromptSpec(
            prompt_id="t", text="test",
            events=[EventSpec(description="event A", order=1)],
        )
        metric = InterOrder()
        result = metric.compute(dynamic_frames, prompt, _make_info())
        assert result.score == 1.0
