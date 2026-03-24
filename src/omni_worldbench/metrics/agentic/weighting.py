"""Adaptive weighting for AgenticScore via MLLM."""

from __future__ import annotations

import json
import re
from typing import Optional

from omni_worldbench.backends.base import VLMBackend


def compute_adaptive_weights(
    prompt_text: str, vlm: Optional[VLMBackend] = None
) -> tuple[float, float, float]:
    """Compute adaptive weights (w_I, w_G, w_C) for AgenticScore.

    Uses MLLM to determine importance of each dimension based on prompt semantics.
    Falls back to equal weights if VLM is unavailable or parsing fails.

    Returns:
        (w_interaction, w_quality, w_controllability) summing to 1.0
    """
    default_weights = (1.0 / 3, 1.0 / 3, 1.0 / 3)

    if vlm is None:
        return default_weights

    query = (
        f"Given this video generation prompt, determine the relative importance of "
        f"three evaluation dimensions. Return a JSON object with weights summing to 1.0.\n\n"
        f'Prompt: "{prompt_text}"\n\n'
        f"Dimensions:\n"
        f"- interaction: How important is it that interactions/actions are correctly depicted?\n"
        f"- quality: How important is visual quality, clarity, and smoothness?\n"
        f"- controllability: How important is following camera/object placement instructions?\n\n"
        f'Return ONLY a JSON object like: {{"interaction": 0.4, "quality": 0.3, "controllability": 0.3}}'
    )

    try:
        response = vlm.query(query, response_format="json")
        # Try to parse JSON from response
        json_match = re.search(r'\{[^}]+\}', response)
        if json_match:
            weights = json.loads(json_match.group())
            w_i = float(weights.get("interaction", 1 / 3))
            w_g = float(weights.get("quality", 1 / 3))
            w_c = float(weights.get("controllability", 1 / 3))

            # Normalize to sum to 1
            total = w_i + w_g + w_c
            if total > 0:
                return (w_i / total, w_g / total, w_c / total)
    except (json.JSONDecodeError, ValueError, KeyError):
        pass

    return default_weights
