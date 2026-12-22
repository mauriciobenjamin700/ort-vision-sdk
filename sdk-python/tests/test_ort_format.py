"""Tests for :func:`ort_vision_sdk.export_ort`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from ort_vision_sdk import Classifier, Detector, Segmenter, export_ort

pytest.importorskip("onnx")

MODELS = Path(__file__).parent / "fixtures" / "models"

CPU = ["cpu"]

STYLES = pytest.mark.parametrize("style", ["fixed", "runtime"])


def _metadata(path: Path) -> dict[str, str]:
    """Read the custom metadata of a model through a CPU session."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return dict(session.get_modelmeta().custom_metadata_map)


@STYLES
def test_writes_ort_and_config(tmp_path: Path, style: str) -> None:
    output = tmp_path / "tiny_detector.ort"

    result = export_ort(str(MODELS / "tiny_detector.onnx"), str(output), style=style)  # type: ignore[arg-type]

    assert result.model == output
    assert result.model.suffix == ".ort"
    assert result.model.is_file()
    assert result.operators_config == tmp_path / "tiny_detector.required_operators.config"
    assert result.operators_config.is_file()
    assert result.operators_config.name.endswith(".required_operators.config")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [result.model.name, result.operators_config.name]
    )


@STYLES
def test_metadata_survives(tmp_path: Path, style: str) -> None:
    result = export_ort(MODELS / "tiny_detector.onnx", tmp_path / "m.ort", style=style)  # type: ignore[arg-type]

    metadata = _metadata(result.model)

    assert metadata["task"] == "detect"
    assert metadata["names"] == "{0: 'cat', 1: 'dog', 2: 'bird'}"
    assert metadata["imgsz"] == "[64, 64]"


@STYLES
def test_predictions_match_onnx(tmp_path: Path, style: str) -> None:
    square = np.zeros((64, 64, 3), dtype=np.uint8)
    small = np.zeros((32, 32, 3), dtype=np.uint8)

    detector_ort = export_ort(MODELS / "tiny_detector.onnx", tmp_path / "d.ort", style=style)  # type: ignore[arg-type]
    expected = Detector(MODELS / "tiny_detector.onnx", providers=CPU).predict(square)[0]
    actual = Detector(detector_ort.model, providers=CPU).predict(square)[0]
    assert len(expected.boxes.cls) > 0
    np.testing.assert_array_equal(actual.boxes.cls, expected.boxes.cls)
    np.testing.assert_allclose(actual.boxes.xyxy, expected.boxes.xyxy)
    np.testing.assert_allclose(actual.boxes.conf, expected.boxes.conf)

    segmenter_ort = export_ort(MODELS / "tiny_segmenter.onnx", tmp_path / "s.ort", style=style)  # type: ignore[arg-type]
    expected_seg = Segmenter(MODELS / "tiny_segmenter.onnx", providers=CPU).predict(square)[0]
    actual_seg = Segmenter(segmenter_ort.model, providers=CPU).predict(square)[0]
    assert len(expected_seg.boxes.cls) > 0
    np.testing.assert_array_equal(actual_seg.boxes.cls, expected_seg.boxes.cls)
    np.testing.assert_allclose(actual_seg.boxes.xyxy, expected_seg.boxes.xyxy)
    np.testing.assert_allclose(actual_seg.boxes.conf, expected_seg.boxes.conf)
    np.testing.assert_allclose(actual_seg.masks.data, expected_seg.masks.data)

    classifier_ort = export_ort(
        MODELS / "tiny_classifier.onnx",
        tmp_path / "c.ort",
        style=style,  # type: ignore[arg-type]
    )
    expected_cls = Classifier(MODELS / "tiny_classifier.onnx", providers=CPU).predict(small)[0]
    actual_cls = Classifier(classifier_ort.model, providers=CPU).predict(small)[0]
    assert actual_cls.probs.top1 == expected_cls.probs.top1
    np.testing.assert_allclose(actual_cls.probs.data, expected_cls.probs.data)


def test_is_silent(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    export_ort(MODELS / "tiny_detector.onnx", tmp_path / "m.ort", style="runtime")

    assert capsys.readouterr().out == ""


@STYLES
def test_honours_external_level_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, style: str
) -> None:
    monkeypatch.setenv("ORT_CONVERT_ONNX_MODELS_TO_ORT_OPTIMIZATION_LEVEL", "basic")
    output = tmp_path / "m.ort"

    result = export_ort(MODELS / "tiny_detector.onnx", output, style=style)  # type: ignore[arg-type]

    assert result.model == output
    assert output.is_file()
    assert result.operators_config == tmp_path / "m.required_operators.config"
    assert result.operators_config.is_file()
    assert _metadata(output)["task"] == "detect"


def test_creates_parents_and_overwrites(tmp_path: Path) -> None:
    output = tmp_path / "a" / "b" / "m.ort"

    export_ort(MODELS / "tiny_detector.onnx", output)
    output.write_bytes(b"stale")
    result = export_ort(MODELS / "tiny_classifier.onnx", output)

    assert result.model == output
    assert _metadata(output)["task"] == "classify"


def test_rejects_non_onnx(tmp_path: Path) -> None:
    produced = export_ort(MODELS / "tiny_detector.onnx", tmp_path / "m.ort")

    with pytest.raises(ValueError, match=r"\.onnx"):
        export_ort(produced.model, tmp_path / "again.ort")


def test_rejects_bad_style(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="style"):
        export_ort(MODELS / "tiny_detector.onnx", tmp_path / "m.ort", style="all")  # type: ignore[arg-type]


def test_missing_model_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        export_ort(tmp_path / "absent.onnx", tmp_path / "m.ort")


def test_missing_onnx_raises_import_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "onnx", None)

    with pytest.raises(ImportError, match=r"ort-vision-sdk\[mobile\]"):
        export_ort(MODELS / "tiny_detector.onnx", tmp_path / "m.ort")


def test_rejects_existing_directory_output(tmp_path: Path) -> None:
    target = tmp_path / "out.ort"
    target.mkdir()

    with pytest.raises(ValueError, match="directory"):
        export_ort(MODELS / "tiny_detector.onnx", target)


def test_rejects_non_ort_output(tmp_path: Path) -> None:
    source = tmp_path / "m.onnx"
    source.write_bytes((MODELS / "tiny_detector.onnx").read_bytes())

    with pytest.raises(ValueError, match=r"\.ort"):
        export_ort(source, source)

    assert source.read_bytes() == (MODELS / "tiny_detector.onnx").read_bytes()


@pytest.mark.parametrize("name", ["x.optimized.onnx", "x.with_runtime_opt.onnx"])
def test_converts_inputs_with_names_the_converter_treats_specially(
    tmp_path: Path, name: str
) -> None:
    source = tmp_path / name
    source.write_bytes((MODELS / "tiny_detector.onnx").read_bytes())

    result = export_ort(source, tmp_path / "out" / "m.ort")

    assert result.model.is_file()
    assert result.operators_config.is_file()
    assert _metadata(result.model)["task"] == "detect"
