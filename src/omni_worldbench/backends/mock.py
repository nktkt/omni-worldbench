"""Mock VLM backend for testing."""

from __future__ import annotations

from typing import Optional

from PIL import Image

from omni_worldbench.backends.base import VLMBackend
from omni_worldbench.registry import register_backend


@register_backend("mock")
class MockVLMBackend(VLMBackend):
    """Deterministic mock backend for testing metric logic."""

    def __init__(
        self,
        default_response: str = "yes",
        default_score: int = 7,
        responses: dict[str, str] | None = None,
    ):
        self.default_response = default_response
        self.default_score = default_score
        self.responses = responses or {}
        self.call_log: list[dict] = []

    def query(
        self,
        prompt: str,
        images: list[Image.Image] | None = None,
        response_format: Optional[str] = None,
    ) -> str:
        self.call_log.append({
            "prompt": prompt,
            "num_images": len(images) if images else 0,
            "response_format": response_format,
        })
        # Check for pattern matches in configured responses
        for pattern, response in self.responses.items():
            if pattern.lower() in prompt.lower():
                return response
        # Default: detect if it's a yes/no question or score request
        if "yes" in prompt.lower() and "no" in prompt.lower():
            return self.default_response
        if "rate" in prompt.lower() or "scale" in prompt.lower():
            return str(self.default_score)
        return self.default_response
