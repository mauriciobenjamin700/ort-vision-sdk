"""Every failure of a task, decoder or preprocess helper is an ``OrtVisionError``.

The reference documents ``except OrtVisionError`` as the net for any SDK failure,
and the web SDK holds the same contract (``sdk-js-web/test/exceptions.test.ts``).
These used to be plain ``ValueError``, so the net let them through. They are still
``ValueError`` as well: code written against the old type keeps working.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from ort_vision_sdk import (
    Classifier,
    Detector,
    ImageLoadError,
    InferenceError,
    ModelLoadError,
    OrtVisionError,
    Segmenter,
)
from ort_vision_sdk.core.backend import InferenceBackend
from ort_vision_sdk.postprocess import decode_yolo, decode_yolo_seg, topk
from ort_vision_sdk.preprocess.image import from_cv2, to_cv2
from tests.test_raise_on_empty import StubBackend

DECODE: dict[str, Any] = {
    "original_size": (32, 32),
    "pad": (0, 0),
    "scale": 1.0,
    "conf_threshold": 0.25,
    "iou_threshold": 0.45,
    "max_detections": 10,
}


def _backend(*outputs: np.ndarray) -> InferenceBackend:
    """Build a stub backend that answers every run with ``outputs``."""
    return StubBackend(
        outputs=list(outputs),
        output_shapes=[tuple(output.shape) for output in outputs],
    )


def _image() -> np.ndarray:
    """Build a blank 32x32 HWC uint8 image."""
    return np.zeros((32, 32, 3), dtype=np.uint8)


@pytest.mark.parametrize(
    ("expected", "message", "action"),
    [
        pytest.param(
            ModelLoadError,
            "Unsupported detector head",
            lambda: Detector("unused.onnx", backend=_backend(), head="ssd"),  # type: ignore[arg-type]
            id="detector-head",
        ),
        pytest.param(
            ModelLoadError,
            "Unsupported segmenter head",
            lambda: Segmenter("unused.onnx", backend=_backend(), head="mask"),  # type: ignore[arg-type]
            id="segmenter-head",
        ),
        pytest.param(
            InferenceError,
            "one 3-D and one 4-D output",
            lambda: Segmenter(
                "unused.onnx",
                backend=_backend(np.zeros((1, 38, 4), dtype=np.float32)),
                labels=["a", "b"],
            ).predict(_image()),
            id="segmenter-outputs",
        ),
        pytest.param(
            InferenceError,
            "1-D vector",
            lambda: Classifier(
                "unused.onnx",
                backend=_backend(np.zeros((1, 2, 2), dtype=np.float32)),
                labels=["a", "b"],
            ).predict(_image()),
            id="classifier-output-rank",
        ),
        pytest.param(
            InferenceError,
            "no probabilities",
            lambda: Classifier(
                "unused.onnx",
                backend=StubBackend(
                    outputs=[np.zeros((1, 0), dtype=np.float32)],
                    output_shapes=[(1, "classes")],
                ),
                labels=["a"],
            ).predict(_image()),
            id="classifier-empty-output",
        ),
        pytest.param(
            InferenceError,
            "channel count",
            lambda: decode_yolo(np.zeros((1, 4, 1), dtype=np.float32), **DECODE),
            id="decode-yolo",
        ),
        pytest.param(
            InferenceError,
            "channel count",
            lambda: decode_yolo_seg(
                np.zeros((1, 9, 1), dtype=np.float32),
                np.zeros((1, 1, 1, 1), dtype=np.float32),
                num_classes=1,
                input_size=(32, 32),
                **DECODE,
            ),
            id="decode-yolo-seg",
        ),
        pytest.param(
            InferenceError,
            "1-D probability vector",
            lambda: topk(np.zeros((2, 2)), k=1),
            id="topk",
        ),
        pytest.param(
            ImageLoadError,
            "from_cv2",
            lambda: from_cv2(np.zeros((4, 4), dtype=np.uint8)),
            id="from-cv2",
        ),
        pytest.param(
            ImageLoadError,
            "to_cv2",
            lambda: to_cv2(np.zeros((4, 4), dtype=np.uint8)),
            id="to-cv2",
        ),
    ],
)
def test_failure_is_typed_and_still_a_value_error(
    expected: type[OrtVisionError],
    message: str,
    action: Callable[[], object],
) -> None:
    with pytest.raises(expected, match=message) as caught:
        action()
    assert isinstance(caught.value, OrtVisionError)
    assert isinstance(caught.value, ValueError)
