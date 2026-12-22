"""Tests for :func:`ort_vision_sdk.convert_to_fp16`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from ort_vision_sdk import Classifier, convert_to_fp16

onnx = pytest.importorskip("onnx")

MODELS = Path(__file__).parent / "fixtures" / "models"

CPU = ["cpu"]


@pytest.fixture
def converted(tmp_path: Path) -> Path:
    """``tiny_classifier.onnx`` converted to FP16."""
    return convert_to_fp16(MODELS / "tiny_classifier.onnx", tmp_path / "fp16.onnx")


def _weighted_model(path: Path) -> Path:
    """Write a model with a real float32 initializer, which the fixtures lack."""
    helper = onnx.helper
    values = np.random.default_rng(0).uniform(-2.0, 2.0, size=(3, 4)).astype(np.float32)
    weights = onnx.numpy_helper.from_array(values, "weights")
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["images"], ["pooled"], axes=[2, 3], keepdims=0),
            helper.make_node("MatMul", ["pooled", "weights"], ["logits"]),
        ],
        "weighted",
        [helper.make_tensor_value_info("images", onnx.TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, [1, 4])],
        [weights],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    onnx.save(model, str(path))
    return path


def test_returns_output_and_creates_parent(tmp_path: Path) -> None:
    output = tmp_path / "nested" / "dir" / "fp16.onnx"

    result = convert_to_fp16(str(MODELS / "tiny_classifier.onnx"), str(output))

    assert result == output
    assert output.is_file()


def test_keeps_float32_io(converted: Path) -> None:
    session = ort.InferenceSession(str(converted), providers=["CPUExecutionProvider"])

    assert [value.type for value in session.get_inputs()] == ["tensor(float)"]
    assert [value.type for value in session.get_outputs()] == ["tensor(float)"]


def test_weights_are_half(tmp_path: Path) -> None:
    out = convert_to_fp16(_weighted_model(tmp_path / "weighted.onnx"), tmp_path / "out.onnx")

    initializers = onnx.load(str(out)).graph.initializer

    assert any(init.data_type == onnx.TensorProto.FLOAT16 for init in initializers)


def test_metadata_survives(converted: Path) -> None:
    session = ort.InferenceSession(str(converted), providers=["CPUExecutionProvider"])
    metadata = session.get_modelmeta().custom_metadata_map

    assert metadata["names"] == "{0: 'ant', 1: 'bee', 2: 'cow', 3: 'doe'}"
    assert metadata["task"] == "classify"


def test_computed_outputs_close_to_fp32(tmp_path: Path) -> None:
    source = _weighted_model(tmp_path / "weighted.onnx")
    out = convert_to_fp16(source, tmp_path / "out.onnx")
    feed = {"images": np.random.default_rng(1).random((1, 3, 8, 8), dtype=np.float32)}

    expected, actual = (
        ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, feed)[0]
        for path in (source, out)
    )

    assert np.ptp(expected) > 0.1
    np.testing.assert_allclose(actual, expected, atol=1e-2)


def test_predictions_close_to_fp32(converted: Path) -> None:
    image = np.zeros((32, 32, 3), dtype=np.uint8)

    expected = Classifier(MODELS / "tiny_classifier.onnx", providers=CPU).predict(image)[0]
    actual = Classifier(converted, providers=CPU).predict(image)[0]

    assert actual.probs.top1 == expected.probs.top1
    np.testing.assert_allclose(actual.probs.data, expected.probs.data, atol=1e-2)


def test_missing_onnx_raises_import_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "onnx", None)

    with pytest.raises(ImportError, match=r"ort-vision-sdk\[mobile\]"):
        convert_to_fp16(MODELS / "tiny_classifier.onnx", tmp_path / "fp16.onnx")


def test_refuses_an_fp16_source_with_float32_io(tmp_path: Path) -> None:
    source = convert_to_fp16(_weighted_model(tmp_path / "weighted.onnx"), tmp_path / "half.onnx")
    output = tmp_path / "nested" / "out.onnx"

    with pytest.raises(ValueError, match=r"half\.onnx is already FP16"):
        convert_to_fp16(source, output)

    assert not output.parent.exists()


def test_missing_model_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        convert_to_fp16(tmp_path / "absent.onnx", tmp_path / "fp16.onnx")
