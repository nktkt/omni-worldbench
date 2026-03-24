"""Tests for mock VLM backend."""

from omni_worldbench.backends.mock import MockVLMBackend


def test_default_response():
    vlm = MockVLMBackend(default_response="yes")
    assert vlm.query("anything") == "yes"


def test_yes_no():
    vlm = MockVLMBackend(default_response="yes")
    assert vlm.query_yes_no("Is this?") is True

    vlm = MockVLMBackend(default_response="no")
    assert vlm.query_yes_no("Is this?") is False


def test_score():
    vlm = MockVLMBackend(default_score=8)
    score = vlm.query_score("Rate this")
    assert 0.0 <= score <= 1.0
    # (8 - 1) / (10 - 1) = 7/9 ≈ 0.778
    assert abs(score - 7 / 9) < 0.01


def test_pattern_matching():
    vlm = MockVLMBackend(responses={"ball": "yes, I see a ball"})
    result = vlm.query("Does a ball appear?")
    assert "ball" in result


def test_call_log():
    vlm = MockVLMBackend()
    vlm.query("test prompt")
    assert len(vlm.call_log) == 1
    assert vlm.call_log[0]["prompt"] == "test prompt"
    assert vlm.call_log[0]["num_images"] == 0
