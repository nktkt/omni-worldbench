"""Video reading and frame sampling."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from omni_worldbench.types import VideoInfo


def get_video_info(path: str | Path) -> VideoInfo:
    """Get metadata about a video file."""
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0:
            fps = 24.0  # sensible default for broken metadata
        duration = num_frames / fps if num_frames > 0 else 0.0
        return VideoInfo(
            path=path, width=width, height=height, fps=fps,
            num_frames=num_frames, duration=duration,
        )
    finally:
        cap.release()


def read_video_frames(
    path: str | Path,
    max_frames: int | None = None,
    strategy: Literal["uniform", "all"] = "uniform",
) -> np.ndarray:
    """Read video frames as numpy array (T, H, W, C) in RGB.

    Returns empty array (0, H, W, C) if no frames could be read.
    """
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")

    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if total <= 0:
            return np.zeros((0, max(height, 1), max(width, 1), 3), dtype=np.uint8)

        if max_frames is not None and strategy == "uniform" and total > max_frames:
            indices = np.linspace(0, total - 1, max_frames, dtype=int)
        else:
            indices = np.arange(total)

        frames = []
        idx_set = set(indices.tolist())
        for i in range(total):
            ret, frame = cap.read()
            if not ret:
                break
            if i in idx_set:
                try:
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                except cv2.error:
                    continue  # skip corrupted frames

        if not frames:
            return np.zeros((0, max(height, 1), max(width, 1), 3), dtype=np.uint8)

        return np.stack(frames)
    finally:
        cap.release()


def sample_frames_as_pil(
    path: str | Path,
    num_frames: int = 8,
    strategy: Literal["uniform", "all"] = "uniform",
) -> list[Image.Image]:
    """Sample frames from video as PIL Images."""
    arr = read_video_frames(path, max_frames=num_frames, strategy=strategy)
    return [Image.fromarray(f) for f in arr]


def read_frame_pair(path: str | Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """Read consecutive frame pairs from a video. Returns list of (frame_t, frame_t+1) in RGB."""
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")

    pairs = []
    try:
        ret, prev = cap.read()
        if not ret:
            return pairs
        prev = cv2.cvtColor(prev, cv2.COLOR_BGR2RGB)
        while True:
            ret, curr = cap.read()
            if not ret:
                break
            curr = cv2.cvtColor(curr, cv2.COLOR_BGR2RGB)
            pairs.append((prev, curr))
            prev = curr
    finally:
        cap.release()
    return pairs
