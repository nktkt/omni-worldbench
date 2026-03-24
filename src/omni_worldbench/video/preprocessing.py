"""Video preprocessing utilities."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def resize_frames(frames: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize frames (T, H, W, C) to target (width, height)."""
    w, h = size
    resized = np.stack([
        cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
        for f in frames
    ])
    return resized


def to_grayscale(frames: np.ndarray) -> np.ndarray:
    """Convert RGB frames (T, H, W, C) to grayscale (T, H, W)."""
    return np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames])


def normalize_frames(frames: np.ndarray, scale: float = 1.0 / 255.0) -> np.ndarray:
    """Normalize frame values to [0, 1]."""
    return frames.astype(np.float32) * scale


def frames_to_pil(frames: np.ndarray) -> list[Image.Image]:
    """Convert numpy frames (T, H, W, C) to list of PIL Images."""
    return [Image.fromarray(f) for f in frames]


def pil_to_frames(images: list[Image.Image]) -> np.ndarray:
    """Convert list of PIL Images to numpy frames."""
    return np.stack([np.array(img) for img in images])


def compute_hsv_diff(frame1: np.ndarray, frame2: np.ndarray) -> float:
    """Compute mean HSV difference between two RGB frames."""
    hsv1 = cv2.cvtColor(frame1, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv2 = cv2.cvtColor(frame2, cv2.COLOR_RGB2HSV).astype(np.float32)
    return float(np.mean(np.abs(hsv1 - hsv2)))
