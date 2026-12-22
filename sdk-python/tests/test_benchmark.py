"""Tests for :func:`ort_vision_sdk.benchmark_model`."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime
import pytest

import ort_vision_sdk.benchmark
from ort_vision_sdk import (
    STAGES,
    BenchmarkReport,
    Segmenter,
    StageStats,
    benchmark_model,
    convert_to_fp16,
    export_ort,
)
from ort_vision_sdk.tasks.factory import TaskName, build_task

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


def _fake_task(predict: Callable[[np.ndarray], list[SimpleNamespace]]) -> SimpleNamespace:
    """A stand-in task exposing only what ``benchmark_model`` reads."""
    raw = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    return SimpleNamespace(predict=predict, session=SimpleNamespace(raw=raw))


def test_warmup_is_discarded_and_images_cycle(monkeypatch: pytest.MonkeyPatch) -> None:
    images = [np.full((2, 2, 3), value, dtype=np.uint8) for value in (1, 2)]
    costs = [(1000.0, 1000.0, 1000.0, 1000.0)] * 2 + [
        (10.0, 0.0, 0.0, 1.0),
        (0.0, 20.0, 0.0, 1.0),
        (0.0, 0.0, 30.0, 1.0),
    ]
    seen: list[int] = []

    def predict(image: np.ndarray) -> list[SimpleNamespace]:
        seen.append(int(image[0, 0, 0]))
        return [SimpleNamespace(speed=dict(zip(STAGES, costs[len(seen) - 1], strict=True)))]

    task = _fake_task(predict)
    monkeypatch.setattr(ort_vision_sdk.benchmark, "build_task", lambda *args, **kwargs: task)

    report = benchmark_model(
        MODELS / "tiny_detector.onnx", images, task="detect", runs=3, warmup=2
    )

    assert seen == [1, 2, 1, 2, 1]
    assert report.stages["inference"] == StageStats(p50=0.0, p95=pytest.approx(27.0))
    assert report.total == StageStats(p50=21.0, p95=pytest.approx(30.0))


def test_session_ms_is_the_median_of_builds_after_priming(
    monkeypatch: pytest.MonkeyPatch, square_image: np.ndarray
) -> None:
    clock = [0.0]
    costs = iter([1000.0, 1.0, 2.0, 9.0, 3.0, 50.0])
    built: list[SimpleNamespace] = []
    used: list[int] = []

    def build(*args: object, **kwargs: object) -> SimpleNamespace:
        clock[0] += next(costs) / 1000.0
        index = len(built)

        def predict(image: np.ndarray) -> list[SimpleNamespace]:
            used.append(index)
            return [SimpleNamespace(speed=dict.fromkeys(STAGES, 1.0))]

        built.append(_fake_task(predict))
        return built[-1]

    monkeypatch.setattr(ort_vision_sdk.benchmark, "build_task", build)
    monkeypatch.setattr(
        ort_vision_sdk.benchmark, "time", SimpleNamespace(perf_counter=lambda: clock[0])
    )

    report = benchmark_model(
        MODELS / "tiny_detector.onnx", [square_image], task="detect", runs=2, warmup=0
    )

    assert len(built) == 6
    assert report.session_ms == pytest.approx(3.0)
    assert used == [5, 5]


@pytest.mark.parametrize(
    ("filename", "name"),
    [("tiny_detector.onnx", "detect"), ("tiny_classifier.onnx", "classify")],
)
def test_inferred_task_is_passed_explicitly_to_timed_builds(
    monkeypatch: pytest.MonkeyPatch,
    square_image: np.ndarray,
    filename: str,
    name: str,
) -> None:
    received: list[str | None] = []

    def build(model: Path, task: TaskName | None = None, **kwargs: object) -> object:
        received.append(task)
        return build_task(model, task)

    monkeypatch.setattr(ort_vision_sdk.benchmark, "build_task", build)

    benchmark_model(MODELS / filename, [square_image], runs=1, warmup=0, session_runs=2)

    assert received == [None, name, name]


def test_segmenter_task_name_is_resolved(monkeypatch: pytest.MonkeyPatch) -> None:
    segmenter = object.__new__(Segmenter)

    assert ort_vision_sdk.benchmark._task_name(segmenter) == "segment"


@pytest.mark.parametrize(
    "single", ["a.jpg", b"bytes", Path("a.jpg"), np.zeros((4, 4, 3), dtype=np.uint8)]
)
def test_rejects_a_single_image(tmp_path: Path, single: object) -> None:
    with pytest.raises(ValueError, match="sequence of images"):
        benchmark_model(tmp_path / "missing.onnx", single)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("count", "runs", "warmup", "session_runs", "message"),
    [
        (0, 1, 0, 1, "images"),
        (1, 0, 0, 1, "runs"),
        (1, 1, -1, 1, "warmup"),
        (1, 1, 0, 0, "session_runs"),
    ],
)
def test_rejects_bad_args(
    tmp_path: Path,
    square_image: np.ndarray,
    count: int,
    runs: int,
    warmup: int,
    session_runs: int,
    message: str,
) -> None:
    images = [square_image] * count

    for model in (MODELS / "tiny_detector.onnx", tmp_path / "missing.onnx"):
        with pytest.raises(ValueError, match=message):
            benchmark_model(
                model, images, runs=runs, warmup=warmup, session_runs=session_runs
            )
