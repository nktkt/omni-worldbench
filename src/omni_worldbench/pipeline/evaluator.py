"""Main evaluation orchestrator."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from tqdm import tqdm

from omni_worldbench.backends.base import VLMBackend
from omni_worldbench.config import EvalConfig
from omni_worldbench.extraction.cache import (
    _compute_cache_key,
    load_extraction,
    save_extraction,
)
from omni_worldbench.extraction.camera_motion import CameraMotionExtractor
from omni_worldbench.extraction.entity_tracker import EntityTracker
from omni_worldbench.extraction.optical_flow import SimpleOpticalFlowExtractor
from omni_worldbench.metrics.base import MetricBase
from omni_worldbench.pipeline.aggregator import aggregate_results
from omni_worldbench.registry import discover_all, get_backend, list_metrics
from omni_worldbench.suite.schema import PromptSpec
from omni_worldbench.types import (
    EvaluationResult,
    ExtractionResult,
    MetricResult,
    VideoInfo,
)
from omni_worldbench.video.reader import get_video_info, read_video_frames

logger = logging.getLogger(__name__)


class OmniWorldBenchEvaluator:
    """Main evaluator that orchestrates extraction, metrics, and aggregation."""

    def __init__(self, config: Optional[EvalConfig] = None):
        self.config = config or EvalConfig()
        discover_all()
        self._vlm: Optional[VLMBackend] = None
        self._metrics: list[MetricBase] = []
        self._setup()

    def _setup(self):
        """Set up metrics and VLM backend based on config."""
        # Resolve metrics for requested dimensions
        for dim in self.config.metrics.dimensions:
            dim_metrics = list_metrics(dimension=dim)
            for name, cls in dim_metrics.items():
                self._metrics.append(cls(config=self.config))

        # Resolve VLM backend
        vlm_type = self.config.vlm.type
        try:
            backend_cls = get_backend(vlm_type)
            if vlm_type == "mock":
                self._vlm = backend_cls()
            elif vlm_type in ("openai", "anthropic"):
                self._vlm = backend_cls(
                    model=self.config.vlm.model,
                    api_key_env=self.config.vlm.api_key_env,
                    max_retries=self.config.vlm.max_retries,
                    timeout=self.config.vlm.timeout,
                    temperature=self.config.vlm.temperature,
                )
            else:
                self._vlm = backend_cls()
        except KeyError:
            logger.warning("VLM backend '%s' not found, VLM metrics will be skipped", vlm_type)
            self._vlm = None

    def _cache_config_dict(self) -> dict:
        """Build a config dict that uniquely identifies the extraction configuration."""
        return {
            "version": "1",
            "device": self.config.extraction.device,
            "of_model": self.config.extraction.optical_flow.model,
            "of_iters": self.config.extraction.optical_flow.num_iterations,
            "num_frames": self.config.num_frames,
        }

    def _run_extraction(
        self,
        frames: np.ndarray,
        video_info: VideoInfo,
        prompt: PromptSpec,
    ) -> ExtractionResult:
        """Run extraction pipeline, using cache if available."""
        cache_dir = self.config.extraction.cache_dir
        cache_key = _compute_cache_key(video_info.path, self._cache_config_dict())

        # Try cache
        cached = load_extraction(cache_dir, cache_key)
        if cached is not None:
            return cached

        # Determine what extractions are needed
        needed: set[str] = set()
        for metric in self._metrics:
            needed.update(metric.requires_extraction)

        result = ExtractionResult()

        # Optical flow
        if "optical_flow" in needed:
            try:
                import torch  # noqa: F401
                from omni_worldbench.extraction.optical_flow import OpticalFlowExtractor
                flow_extractor = OpticalFlowExtractor(self.config)
            except (ImportError, RuntimeError):
                flow_extractor = SimpleOpticalFlowExtractor(self.config)

            flow_result = flow_extractor.extract(frames, video_info, prompt)
            result.optical_flow = flow_result["optical_flow"]
            result.flow_magnitudes = flow_result["flow_magnitudes"]

            # Camera motion (depends on optical flow)
            cam_extractor = CameraMotionExtractor(self.config)
            cam_result = cam_extractor.extract(
                frames, video_info, prompt, optical_flow=result.optical_flow
            )
            result.camera_translation = cam_result["camera_translation"]
            result.camera_rotation = cam_result["camera_rotation"]

        # Entity tracking
        if "entity_masks" in needed and prompt.entities:
            tracker = EntityTracker(self.config)
            track_result = tracker.extract(frames, video_info, prompt)
            result.entity_masks = track_result["entity_masks"]

        # Save to cache
        try:
            save_extraction(result, cache_dir, cache_key)
        except OSError:
            pass  # cache write failure is non-fatal

        return result

    def evaluate_video(
        self, video_path: str | Path, prompt: PromptSpec
    ) -> EvaluationResult:
        """Evaluate a single video against a prompt."""
        video_path = Path(video_path)
        video_info = get_video_info(video_path)

        # Read frames
        frames = read_video_frames(video_path, max_frames=self.config.num_frames)
        if frames.shape[0] == 0:
            logger.warning("No frames read from %s", video_path)
            return EvaluationResult(
                video_path=video_path, prompt_id=prompt.prompt_id,
                metadata={"error": "no_frames_read"},
            )

        # Run extraction
        extraction = self._run_extraction(frames, video_info, prompt)

        # Compute each metric
        metric_results: dict[str, MetricResult] = {}
        for metric in self._metrics:
            vlm = self._vlm if metric.requires_vlm else None
            if metric.requires_vlm and vlm is None:
                metric_results[metric.name] = MetricResult(
                    name=metric.name, score=0.0,
                    diagnostics={"error": "no_vlm_backend_available"},
                )
                continue
            try:
                result = metric.compute(frames, prompt, video_info, extraction, vlm)
                metric_results[metric.name] = result
            except Exception as e:
                logger.warning("Metric '%s' failed: %s", metric.name, e)
                metric_results[metric.name] = MetricResult(
                    name=metric.name, score=0.0,
                    diagnostics={"error": str(e)},
                )

        # Aggregate into dimensions
        return aggregate_results(video_path, prompt, metric_results, self._metrics)

    def evaluate_batch(
        self,
        video_prompt_pairs: list[tuple[str | Path, PromptSpec]],
    ) -> list[EvaluationResult]:
        """Evaluate multiple videos."""
        results = []
        for video_path, prompt in tqdm(
            video_prompt_pairs, desc="Evaluating videos"
        ):
            try:
                result = self.evaluate_video(video_path, prompt)
            except Exception as e:
                logger.error("Failed to evaluate %s: %s", video_path, e)
                result = EvaluationResult(
                    video_path=Path(video_path), prompt_id=prompt.prompt_id,
                    metadata={"error": str(e)},
                )
            results.append(result)
        return results
