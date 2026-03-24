"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from omni_worldbench.config import EvalConfig
from omni_worldbench.suite.schema import PromptSpec
from omni_worldbench.types import (
    CameraTrajectory,
    EntitySpec,
    EventSpec,
    ExtractionResult,
    VideoInfo,
)


@pytest.fixture
def tmp_video_static(tmp_path: Path) -> Path:
    """Create a static test video (all same frame)."""
    video_path = tmp_path / "static.mp4"
    h, w = 64, 64
    fps = 24
    num_frames = 24

    frame = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))
    for _ in range(num_frames):
        writer.write(frame)
    writer.release()

    return video_path


@pytest.fixture
def tmp_video_dynamic(tmp_path: Path) -> Path:
    """Create a dynamic test video (moving white rectangle)."""
    video_path = tmp_path / "dynamic.mp4"
    h, w = 64, 64
    fps = 24
    num_frames = 24

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))
    for i in range(num_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        x = int(i * (w - 16) / num_frames)
        frame[20:44, x : x + 16] = 255
        writer.write(frame)
    writer.release()

    return video_path


@pytest.fixture
def tmp_video_scene_cut(tmp_path: Path) -> Path:
    """Create a video with a scene cut."""
    video_path = tmp_path / "scene_cut.mp4"
    h, w = 64, 64
    fps = 24

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))

    # First scene: red frames
    for _ in range(12):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :, 2] = 200  # Red in BGR
        writer.write(frame)

    # Second scene: blue frames
    for _ in range(12):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :, 0] = 200  # Blue in BGR
        writer.write(frame)

    writer.release()
    return video_path


@pytest.fixture
def static_frames() -> np.ndarray:
    """Static frames (T, H, W, C) in RGB."""
    frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    return np.stack([frame.copy() for _ in range(16)])


@pytest.fixture
def dynamic_frames() -> np.ndarray:
    """Dynamic frames with moving object."""
    frames = []
    for i in range(16):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        x = int(i * 48 / 16)
        frame[20:44, x : x + 16] = 255
        frames.append(frame)
    return np.stack(frames)


@pytest.fixture
def sample_video_info(tmp_path: Path) -> VideoInfo:
    return VideoInfo(
        path=tmp_path / "test.mp4",
        width=64, height=64, fps=24, num_frames=16, duration=16 / 24,
    )


@pytest.fixture
def sample_prompt() -> PromptSpec:
    return PromptSpec(
        prompt_id="test_001",
        text="A ball rolls across a table and knocks over a glass.",
        entities=[
            EntitySpec(name="ball", expected_actions=["roll"]),
            EntitySpec(name="glass", expected_actions=["fall"]),
        ],
        events=[
            EventSpec(description="ball starts rolling", order=1),
            EventSpec(description="ball hits glass", order=2, expected_outcome="glass falls over"),
            EventSpec(description="glass falls over", order=3),
        ],
        camera_trajectory=CameraTrajectory(motion_type="pan", direction="right"),
    )


@pytest.fixture
def sample_extraction(dynamic_frames: np.ndarray) -> ExtractionResult:
    """Pre-computed extraction result."""
    T, H, W, _ = dynamic_frames.shape
    flow = np.random.randn(T - 1, 2, H, W).astype(np.float32) * 2
    flow_mag = np.sqrt(flow[:, 0] ** 2 + flow[:, 1] ** 2)

    ball_mask = np.zeros((T, H, W), dtype=bool)
    ball_mask[:, 20:44, 10:30] = True

    return ExtractionResult(
        optical_flow=flow,
        flow_magnitudes=flow_mag,
        entity_masks={"ball": ball_mask},
        camera_translation=np.random.randn(T - 1, 2).astype(np.float32),
        camera_rotation=np.abs(np.random.randn(T - 1).astype(np.float32)) * 0.1,
    )


@pytest.fixture
def eval_config() -> EvalConfig:
    config = EvalConfig()
    config.extraction.device = "cpu"
    config.vlm.type = "mock"
    return config
