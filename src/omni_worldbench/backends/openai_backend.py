"""OpenAI VLM backend (GPT-4o, GPT-4.1)."""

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


@register_backend("openai")
class OpenAIBackend(VLMBackend):
    """OpenAI API backend for VLM queries."""

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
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
                    f"OpenAI API key not provided. Set {self._api_key_env} env var "
                    f"or pass api_key parameter."
                )
            try:
                from openai import OpenAI
            except ImportError:
                raise ImportError("Install openai: pip install openai")
            self._client = OpenAI(
                api_key=self._api_key,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
        return self._client

    def _encode_image(self, image: Image.Image) -> str:
        """Encode PIL Image to base64 data URL."""
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f"data:image/jpeg;base64,{b64}"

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
                content.append({
                    "type": "image_url",
                    "image_url": {"url": self._encode_image(img), "detail": "low"},
                })
        content.append({"type": "text", "text": prompt})

        kwargs = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.temperature,
            "max_tokens": 256,
        }

        try:
            response = client.chat.completions.create(**kwargs)
            return response.choices[0].message.content or ""
        except Exception as e:
            logger.warning("OpenAI API call failed: %s", e)
            return ""
