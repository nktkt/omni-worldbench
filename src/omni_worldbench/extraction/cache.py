"""Extraction result caching."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

from omni_worldbench.types import ExtractionResult

logger = logging.getLogger(__name__)

# Chunk size for incremental file hashing
_HASH_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB


def _compute_cache_key(video_path: Path, config_dict: dict[str, Any]) -> str:
    """Compute cache key from video file hash and config.

    Hashes multiple chunks of the file (start, middle, end) plus file size
    to reduce collision risk without reading the entire file.
    """
    hasher = hashlib.sha256()
    file_size = video_path.stat().st_size
    hasher.update(str(file_size).encode())

    with open(video_path, "rb") as f:
        # Read first chunk
        hasher.update(f.read(_HASH_CHUNK_SIZE))
        # Read middle chunk
        if file_size > 2 * _HASH_CHUNK_SIZE:
            f.seek(file_size // 2)
            hasher.update(f.read(_HASH_CHUNK_SIZE))
        # Read last chunk
        if file_size > _HASH_CHUNK_SIZE:
            f.seek(max(0, file_size - _HASH_CHUNK_SIZE))
            hasher.update(f.read(_HASH_CHUNK_SIZE))

    hasher.update(json.dumps(config_dict, sort_keys=True).encode())
    return hasher.hexdigest()[:20]


def save_extraction(
    result: ExtractionResult, cache_dir: Path, cache_key: str
) -> None:
    """Save extraction result to disk cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    prefix = cache_dir / cache_key

    arrays: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = dict(result.metadata)

    if result.optical_flow is not None:
        arrays["optical_flow"] = result.optical_flow
    if result.flow_magnitudes is not None:
        arrays["flow_magnitudes"] = result.flow_magnitudes
    if result.camera_translation is not None:
        arrays["camera_translation"] = result.camera_translation
    if result.camera_rotation is not None:
        arrays["camera_rotation"] = result.camera_rotation
    if result.entity_masks is not None:
        for name, mask in result.entity_masks.items():
            arrays[f"entity_mask_{name}"] = mask
        metadata["entity_names"] = list(result.entity_masks.keys())

    if arrays:
        np.savez_compressed(str(prefix.with_suffix(".npz")), **arrays)

    with open(str(prefix.with_suffix(".json")), "w", encoding="utf-8") as f:
        json.dump(metadata, f)


def load_extraction(cache_dir: Path, cache_key: str) -> Optional[ExtractionResult]:
    """Load extraction result from disk cache. Returns None if not cached."""
    prefix = cache_dir / cache_key
    npz_path = prefix.with_suffix(".npz")
    json_path = prefix.with_suffix(".json")

    if not json_path.exists():
        return None

    try:
        with open(str(json_path), encoding="utf-8") as f:
            metadata = json.load(f)

        arrays: dict[str, np.ndarray] = {}
        if npz_path.exists():
            with np.load(str(npz_path)) as data:
                arrays = dict(data)
    except (json.JSONDecodeError, OSError, ValueError) as e:
        logger.warning("Failed to load cache %s: %s", cache_key, e)
        return None

    entity_masks = None
    entity_names = metadata.pop("entity_names", None)
    if entity_names:
        entity_masks = {}
        for name in entity_names:
            key = f"entity_mask_{name}"
            if key in arrays:
                entity_masks[name] = arrays.pop(key)

    return ExtractionResult(
        optical_flow=arrays.get("optical_flow"),
        flow_magnitudes=arrays.get("flow_magnitudes"),
        camera_translation=arrays.get("camera_translation"),
        camera_rotation=arrays.get("camera_rotation"),
        entity_masks=entity_masks,
        metadata=metadata,
    )


def has_cache(cache_dir: Path, cache_key: str) -> bool:
    """Check if a cache entry exists."""
    return (cache_dir / cache_key).with_suffix(".json").exists()
