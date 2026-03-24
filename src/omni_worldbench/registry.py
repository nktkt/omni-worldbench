"""Registry for metrics and backends."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from omni_worldbench.backends.base import VLMBackend
    from omni_worldbench.metrics.base import MetricBase

_METRIC_REGISTRY: dict[str, type[MetricBase]] = {}
_BACKEND_REGISTRY: dict[str, type[VLMBackend]] = {}


def register_metric(name: str, dimension: str):
    """Decorator to register a metric class."""

    def decorator(cls: type[MetricBase]) -> type[MetricBase]:
        cls.name = name
        cls.dimension = dimension
        _METRIC_REGISTRY[name] = cls
        return cls

    return decorator


def register_backend(name: str):
    """Decorator to register a VLM backend class."""

    def decorator(cls: type[VLMBackend]) -> type[VLMBackend]:
        _BACKEND_REGISTRY[name] = cls
        return cls

    return decorator


def get_metric(name: str) -> type[MetricBase]:
    if name not in _METRIC_REGISTRY:
        raise KeyError(f"Metric '{name}' not found. Available: {list(_METRIC_REGISTRY.keys())}")
    return _METRIC_REGISTRY[name]


def get_backend(name: str) -> type[VLMBackend]:
    if name not in _BACKEND_REGISTRY:
        raise KeyError(f"Backend '{name}' not found. Available: {list(_BACKEND_REGISTRY.keys())}")
    return _BACKEND_REGISTRY[name]


def list_metrics(dimension: str | None = None) -> dict[str, type[MetricBase]]:
    if dimension is None:
        return dict(_METRIC_REGISTRY)
    return {k: v for k, v in _METRIC_REGISTRY.items() if v.dimension == dimension}


def list_backends() -> dict[str, type[VLMBackend]]:
    return dict(_BACKEND_REGISTRY)


def discover_all() -> None:
    """Import all metric and backend modules to trigger registration."""
    import importlib

    metric_modules = [
        "omni_worldbench.metrics.quality.imaging_quality",
        "omni_worldbench.metrics.quality.temporal_flicker",
        "omni_worldbench.metrics.quality.motion_smoothness",
        "omni_worldbench.metrics.quality.content_alignment",
        "omni_worldbench.metrics.quality.dynamic_degree",
        "omni_worldbench.metrics.controllability.camera_control",
        "omni_worldbench.metrics.controllability.object_control",
        "omni_worldbench.metrics.controllability.scene_transition",
        "omni_worldbench.metrics.interaction.interstab_l",
        "omni_worldbench.metrics.interaction.interstab_n",
        "omni_worldbench.metrics.interaction.intercov",
        "omni_worldbench.metrics.interaction.interorder",
        "omni_worldbench.metrics.agentic.score",
    ]
    backend_modules = [
        "omni_worldbench.backends.mock",
        "omni_worldbench.backends.openai_backend",
        "omni_worldbench.backends.anthropic_backend",
    ]
    for mod in metric_modules + backend_modules:
        try:
            importlib.import_module(mod)
        except ImportError:
            pass
