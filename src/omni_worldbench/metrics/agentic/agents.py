"""Three evaluation agents for AgenticScore."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image

from omni_worldbench.backends.base import VLMBackend
from omni_worldbench.constants import VLM_DEFAULT_NUM_FRAMES


class InteractionEffectAgent:
    """Agent for holistic interaction effect assessment."""

    def evaluate(
        self, frames: np.ndarray, prompt_text: str, vlm: VLMBackend
    ) -> float:
        T = frames.shape[0]
        indices = np.linspace(0, T - 1, min(T, VLM_DEFAULT_NUM_FRAMES), dtype=int)
        images = [Image.fromarray(frames[i]) for i in indices]

        prompt = (
            f"You are evaluating a generated video for interaction fidelity.\n\n"
            f"The video was generated from this prompt:\n"
            f'"{prompt_text}"\n\n'
            f"These are representative frames sampled from the video (in chronological order).\n\n"
            f"Evaluate how faithfully the video depicts the described interactions:\n"
            f"- Do the specified actions actually happen?\n"
            f"- Are cause-effect relationships correctly represented?\n"
            f"- Is the physical behavior plausible?\n"
            f"- Are interaction effects visible and coherent?"
        )

        return vlm.query_score(prompt, images, min_score=1, max_score=10)


class VideoQualityAgent:
    """Agent for holistic video quality assessment."""

    def evaluate(
        self, frames: np.ndarray, prompt_text: str, vlm: VLMBackend
    ) -> float:
        T = frames.shape[0]
        indices = np.linspace(0, T - 1, min(T, VLM_DEFAULT_NUM_FRAMES), dtype=int)
        images = [Image.fromarray(frames[i]) for i in indices]

        prompt = (
            f"You are evaluating the visual quality of a generated video.\n\n"
            f"The video was generated from this prompt:\n"
            f'"{prompt_text}"\n\n'
            f"Evaluate overall visual quality:\n"
            f"- Image clarity and sharpness\n"
            f"- Temporal consistency (no flickering or artifacts)\n"
            f"- Motion smoothness and naturalness\n"
            f"- Visual realism and aesthetic quality"
        )

        return vlm.query_score(prompt, images, min_score=1, max_score=10)


class ControllabilityAgent:
    """Agent for holistic controllability assessment."""

    def evaluate(
        self, frames: np.ndarray, prompt_text: str, vlm: VLMBackend
    ) -> float:
        T = frames.shape[0]
        indices = np.linspace(0, T - 1, min(T, VLM_DEFAULT_NUM_FRAMES), dtype=int)
        images = [Image.fromarray(frames[i]) for i in indices]

        prompt = (
            f"You are evaluating how well a generated video follows its instructions.\n\n"
            f"The video was generated from this prompt:\n"
            f'"{prompt_text}"\n\n'
            f"Evaluate controllability:\n"
            f"- Does the video show the specified scene and objects?\n"
            f"- Does the camera move as described?\n"
            f"- Are the specified entities present and behaving as instructed?\n"
            f"- Does the video maintain a single coherent scene?"
        )

        return vlm.query_score(prompt, images, min_score=1, max_score=10)
