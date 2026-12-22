"""Tests for :func:`ort_vision_sdk.benchmark_model`."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime
import pytest

import ort_vision_sdk.benchmark
from ort_vision_sdk import (
    STAGES,
    BenchmarkReport,
    StageStats,
    benchmark_model,
    convert_to_fp16,
    export_ort,
)

MODELS = Path(__file__).parent / "fixtures" / "models"


@pytest.fixture
def square_image() -> np.ndarray:
    """A 64x64 black image — the fixture models ignore pixel values."""
    return np.zeros((64, 64, 3), dtype=np.uint8)


def test_report_shape(square_image: np.ndarray) -> None:
    model = MODELS / "tiny_detector.onnx"

    report = benchmark_model(model, [square_image], runs=3, warmup=1)

    assert isinstance(report, BenchmarkReport)
    assert report.model == model
    assert report.size_bytes == model.stat().st_size
    assert report.session_ms > 0
    assert set(report.stages) == set(STAGES)
    for stats in [*report.stages.values(), report.total]:
        assert isinstance(stats, StageStats)
        assert 0 <= stats.p50 <= stats.p95
    assert report.runs == 3
    assert "CPUExecutionProvider" in report.providers
    assert report.ort_version == onnxruntime.__version__


def test_accepts_ort_and_fp16_variants(tmp_path: Path, square_image: np.ndarray) -> None:
    pytest.importorskip("onnx")
    source = MODELS / "tiny_classifier.onnx"
    ort_model = export_ort(source, tmp_path / "m.ort").model
    fp16_model = convert_to_fp16(source, tmp_path / "m.fp16.onnx")

    for variant in (ort_model, fp16_model):
        report = benchmark_model(variant, [square_image], runs=2, warmup=0)

        assert report.model == variant
        assert report.size_bytes == variant.stat().st_size


def test_task_inferred_and_explicit(square_image: np.ndarray) -> None:
    model = MODELS / "tiny_detector_no_metadata.onnx"

    with pytest.raises(ValueError, match="Pass task="):
        benchmark_model(model, [square_image], runs=1, warmup=0)

    report = benchmark_model(model, [square_image], task="detect", runs=1, warmup=0)

    assert report.runs == 1


def test_warmup_is_discarded_and_images_cycle(monkeypatch: pytest.MonkeyPatch) -> None:
    images = [np.full((2, 2, 3), value, dtype=np.uint8) for value in (1, 2)]
    seen: list[int] = []

    def predict(image: np.ndarray) -> list[SimpleNamespace]:
        seen.append(int(image[0, 0, 0]))
        cost = 1000.0 if len(seen) <= 2 else float(len(seen) - 2)
        return [SimpleNamespace(speed={stage: cost for stage in STAGES})]

    raw = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    task = SimpleNamespace(predict=predict, session=SimpleNamespace(raw=raw))
    monkeypatch.setattr(ort_vision_sdk.benchmark, "build_task", lambda *args, **kwargs: task)

    report = benchmark_model(MODELS / "tiny_detector.onnx", images, runs=3, warmup=2)

    assert seen == [1, 2, 1, 2, 1]
    assert report.stages["inference"] == StageStats(p50=2.0, p95=pytest.approx(2.9))
    assert report.total == StageStats(p50=8.0, p95=pytest.approx(11.6))


@pytest.mark.parametrize(
    ("count", "runs", "warmup", "message"),
    [(0, 1, 0, "images"), (1, 0, 0, "runs"), (1, 1, -1, "warmup")],
)
def test_rejects_bad_args(
    tmp_path: Path,
    square_image: np.ndarray,
    count: int,
    runs: int,
    warmup: int,
    message: str,
) -> None:
    images = [square_image] * count

    for model in (MODELS / "tiny_detector.onnx", tmp_path / "missing.onnx"):
        with pytest.raises(ValueError, match=message):
            benchmark_model(model, images, runs=runs, warmup=warmup)
