"""VLM backend protocol and base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from PIL import Image


class VLMBackend(ABC):
    """Abstract base class for VLM/MLLM backends."""

    @abstractmethod
    def query(
        self,
        prompt: str,
        images: list[Image.Image] | None = None,
        response_format: Optional[str] = None,
    ) -> str:
        """Send a prompt with optional images to the VLM.

        Args:
            prompt: Text prompt.
            images: Optional list of PIL images.
            response_format: Optional hint for response format (e.g., "json").

        Returns:
            Text response from the VLM.
        """
        ...

    def query_yes_no(
        self,
        question: str,
        images: list[Image.Image] | None = None,
    ) -> bool:
        """Ask a yes/no question. Returns True for yes."""
        prompt = (
            f"{question}\n\n"
            "Answer with exactly one word: 'yes' or 'no'."
        )
        response = self.query(prompt, images).strip().lower()
        if not response:
            return False  # empty response treated as no
        # Check for "yes" more robustly
        return response.startswith("yes") or response in ("y", "true")

    def query_score(
        self,
        prompt: str,
        images: list[Image.Image] | None = None,
        min_score: int = 1,
        max_score: int = 10,
    ) -> float:
        """Ask for a numeric score. Returns normalized value in [0, 1]."""
        full_prompt = (
            f"{prompt}\n\n"
            f"Rate on a scale of {min_score} to {max_score}. "
            f"Respond with only the number."
        )
        response = self.query(full_prompt, images).strip()
        if not response:
            return 0.5  # fallback for empty response
        # Extract first number from response
        import re
        match = re.search(r'\d+\.?\d*', response)
        if match:
            try:
                score = float(match.group())
                score = max(min_score, min(max_score, score))
                return (score - min_score) / (max_score - min_score)
            except ValueError:
                pass
        return 0.5  # fallback
