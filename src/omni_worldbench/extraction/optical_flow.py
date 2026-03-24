"""Optical flow extraction using RAFT."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from omni_worldbench.config import EvalConfig
from omni_worldbench.extraction.base import Extractor
from omni_worldbench.suite.schema import PromptSpec
from omni_worldbench.types import VideoInfo


class OpticalFlowExtractor(Extractor):
    """Extract optical flow using torchvision RAFT model."""

    name = "optical_flow"

    def __init__(self, config: Optional[EvalConfig] = None):
        super().__init__(config)
        self._model = None
        self._transforms = None

    def _load_model(self):
        """Lazy-load RAFT model."""
        if self._model is not None:
            return

        import torch
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

        device_str = "cuda" if self.config is None else self.config.extraction.device
        if device_str == "cuda" and not torch.cuda.is_available():
            device_str = "cpu"

        self._device = torch.device(device_str)
        weights = Raft_Large_Weights.DEFAULT
        self._model = raft_large(weights=weights).to(self._device).eval()
        self._transforms = weights.transforms()

    def extract(
        self,
        frames: np.ndarray,
        video_info: VideoInfo,
        prompt: Optional[PromptSpec] = None,
    ) -> dict[str, Any]:
        """Extract optical flow between consecutive frames.

        Returns dict with:
            - optical_flow: (T-1, 2, H, W) flow fields
            - flow_magnitudes: (T-1, H, W) flow magnitude
        """
        self._load_model()

        import torch

        T = frames.shape[0]
        if T < 2:
            h, w = frames.shape[1], frames.shape[2]
            return {
                "optical_flow": np.zeros((0, 2, h, w), dtype=np.float32),
                "flow_magnitudes": np.zeros((0, h, w), dtype=np.float32),
            }

        all_flows = []
        with torch.no_grad():
            for i in range(T - 1):
                img1 = torch.from_numpy(frames[i]).permute(2, 0, 1).float().unsqueeze(0)
                img2 = torch.from_numpy(frames[i + 1]).permute(2, 0, 1).float().unsqueeze(0)

                img1_t, img2_t = self._transforms(img1, img2)
                img1_t = img1_t.to(self._device)
                img2_t = img2_t.to(self._device)

                flow = self._model(img1_t, img2_t)[-1]  # last iteration
                all_flows.append(flow.squeeze(0).cpu().numpy())

        optical_flow = np.stack(all_flows)  # (T-1, 2, H, W)
        flow_magnitudes = np.sqrt(
            optical_flow[:, 0] ** 2 + optical_flow[:, 1] ** 2
        )  # (T-1, H, W)

        return {
            "optical_flow": optical_flow,
            "flow_magnitudes": flow_magnitudes,
        }


class SimpleOpticalFlowExtractor(Extractor):
    """Fallback optical flow using OpenCV Farneback (no GPU required)."""

    name = "optical_flow_simple"

    def extract(
        self,
        frames: np.ndarray,
        video_info: VideoInfo,
        prompt: Optional[PromptSpec] = None,
    ) -> dict[str, Any]:
        import cv2

        T = frames.shape[0]
        if T < 2:
            h, w = frames.shape[1], frames.shape[2]
            return {
                "optical_flow": np.zeros((0, 2, h, w), dtype=np.float32),
                "flow_magnitudes": np.zeros((0, h, w), dtype=np.float32),
            }

        all_flows = []
        for i in range(T - 1):
            gray1 = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
            gray2 = cv2.cvtColor(frames[i + 1], cv2.COLOR_RGB2GRAY)
            flow = cv2.calcOpticalFlowFarneback(
                gray1, gray2, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
            )
            # flow shape: (H, W, 2) -> (2, H, W)
            all_flows.append(flow.transpose(2, 0, 1))

        optical_flow = np.stack(all_flows).astype(np.float32)
        flow_magnitudes = np.sqrt(
            optical_flow[:, 0] ** 2 + optical_flow[:, 1] ** 2
        )

        return {
            "optical_flow": optical_flow,
            "flow_magnitudes": flow_magnitudes,
        }
