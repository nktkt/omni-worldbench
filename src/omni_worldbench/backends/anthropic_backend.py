"""Anthropic VLM backend (Claude)."""

from __future__ import annotations

import base64
import io
import logging
import os
from typing import Optional

from PIL import Image

from omni_worldbench.backends.base import VLMBackend
from omni_worldbench.registry import register_backend

logger = logging.getLogger(__name__)


@register_backend("anthropic")
class AnthropicBackend(VLMBackend):
    """Anthropic API backend for VLM queries."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        api_key: str | None = None,
        api_key_env: str = "ANTHROPIC_API_KEY",
        max_retries: int = 3,
        timeout: int = 60,
        temperature: float = 0.0,
    ):
        self.model = model
        self._api_key_env = api_key_env
        self._api_key: str | None = api_key or os.environ.get(api_key_env) or None
        self.max_retries = max_retries
        self.timeout = timeout
        self.temperature = temperature
        self._client = None

    def _get_client(self):
        if self._client is None:
            if not self._api_key:
                raise ValueError(
                    f"Anthropic API key not provided. Set {self._api_key_env} env var "
                    f"or pass api_key parameter."
                )
            try:
                import anthropic
            except ImportError:
                raise ImportError("Install anthropic: pip install anthropic")
            self._client = anthropic.Anthropic(
                api_key=self._api_key,
                max_retries=self.max_retries,
                timeout=self.timeout,
            )
        return self._client

    def _encode_image(self, image: Image.Image) -> dict:
        """Encode PIL Image for Anthropic API."""
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode()
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": b64,
            },
        }

    def query(
        self,
        prompt: str,
        images: list[Image.Image] | None = None,
        response_format: Optional[str] = None,
    ) -> str:
        client = self._get_client()

        content = []
        if images:
            for img in images:
                content.append(self._encode_image(img))
        content.append({"type": "text", "text": prompt})

        try:
            response = client.messages.create(
                model=self.model,
                max_tokens=256,
                temperature=self.temperature,
                messages=[{"role": "user", "content": content}],
            )
            return response.content[0].text if response.content else ""
        except Exception as e:
            logger.warning("Anthropic API call failed: %s", e)
            return ""
