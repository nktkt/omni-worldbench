"""Tests for metric and backend registry."""

from omni_worldbench.registry import (
    discover_all,
    get_backend,
    get_metric,
    list_backends,
    list_metrics,
)


def test_discover_all():
    discover_all()
    metrics = list_metrics()
    # Should have at least the core metrics registered
    assert len(metrics) > 0


def test_list_metrics_by_dimension():
    discover_all()
    quality_metrics = list_metrics(dimension="quality")
    assert "temporal_flicker" in quality_metrics
    assert "imaging_quality" in quality_metrics


def test_get_metric():
    discover_all()
    cls = get_metric("temporal_flicker")
    assert cls.dimension == "quality"


def test_get_backend():
    discover_all()
    cls = get_backend("mock")
    assert cls is not None


def test_list_backends():
    discover_all()
    backends = list_backends()
    assert "mock" in backends
