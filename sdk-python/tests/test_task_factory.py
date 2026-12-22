"""Tests for the internal :func:`ort_vision_sdk.tasks.factory.build_task`."""

from __future__ import annotations

from pathlib import Path

import pytest

from ort_vision_sdk import Classifier, Detector, Segmenter
from ort_vision_sdk.tasks.factory import build_task

MODELS = Path(__file__).parent / "fixtures" / "models"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("tiny_detector.onnx", Detector),
        ("tiny_segmenter.onnx", Segmenter),
        ("tiny_classifier.onnx", Classifier),
    ],
)
def test_reads_task_from_metadata(name: str, expected: type) -> None:
    assert isinstance(build_task(MODELS / name), expected)


def test_explicit_task_wins() -> None:
    model = build_task(MODELS / "tiny_detector_no_metadata.onnx", "detect")
    assert isinstance(model, Detector)


def test_undeclared_task_raises() -> None:
    with pytest.raises(ValueError, match="Pass task="):
        build_task(MODELS / "tiny_detector_no_metadata.onnx")


def test_unknown_task_raises() -> None:
    with pytest.raises(ValueError, match="task must be"):
        build_task(MODELS / "tiny_detector.onnx", "pose")  # type: ignore[arg-type]
