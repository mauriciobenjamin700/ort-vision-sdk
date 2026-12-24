"""``max_detections`` is a shortcut, so it may not change what NMS answers.

The pass is greedy in score order, which makes a capped result a prefix of the
full one. The web suite pins the same property
(``sdk-js-web/test/nms.equivalence.test.ts``).
"""

from __future__ import annotations

import numpy as np
import pytest

from ort_vision_sdk.postprocess.detection import (
    MATRIX_NMS_LIMIT,
    batched_nms,
    decode_yolo_anchors,
    nms,
)

LIMITS = [0, 1, 7, 100, 10_000]


def _boxes(count: int, *, tied: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build overlapping boxes, scores (few distinct ones when ``tied``) and classes."""
    generator = np.random.default_rng(count + tied)
    centers = generator.uniform(0, 640, (count, 2))
    sides = generator.uniform(5, 120, (count, 2))
    boxes = np.hstack([centers - sides / 2, centers + sides / 2]).astype(np.float32)
    scores = generator.uniform(0.25, 1.0, count).astype(np.float32)
    if tied:
        scores = np.round(scores * 4) / 4
    return boxes, scores, generator.integers(0, 5, count, dtype=np.int64)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("count", [1, 300, MATRIX_NMS_LIMIT, MATRIX_NMS_LIMIT + 1, 1500])
@pytest.mark.parametrize("limit", LIMITS)
def test_capped_nms_is_a_prefix_of_the_full_one(count: int, limit: int, tied: bool) -> None:
    boxes, scores, class_ids = _boxes(count, tied=tied)

    full = nms(boxes, scores, 0.45)
    capped = nms(boxes, scores, 0.45, max_detections=limit)
    np.testing.assert_array_equal(capped, full[:limit])
    assert capped.dtype == full.dtype

    full = batched_nms(boxes, scores, class_ids, 0.45)
    capped = batched_nms(boxes, scores, class_ids, 0.45, max_detections=limit)
    np.testing.assert_array_equal(capped, full[:limit])
    assert capped.dtype == full.dtype


@pytest.mark.parametrize("num_classes", [1, 4])
@pytest.mark.parametrize("limit", LIMITS)
def test_capped_decode_is_a_prefix_of_the_full_one(num_classes: int, limit: int) -> None:
    generator = np.random.default_rng(num_classes)
    output = np.zeros((1, 4 + num_classes, 900), dtype=np.float32)
    output[0, :2] = generator.uniform(0, 640, (2, 900))
    output[0, 2:4] = generator.uniform(10, 100, (2, 900))
    output[0, 4:] = generator.uniform(0, 1, (num_classes, 900))

    def decode(max_detections: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return decode_yolo_anchors(
            output,
            num_classes=num_classes,
            original_size=(640, 640),
            pad=(0, 0),
            scale=1.0,
            conf_threshold=0.25,
            iou_threshold=0.45,
            max_detections=max_detections,
        )

    full = decode(900)
    assert full[0].size > 100
    for capped, complete in zip(decode(limit), full, strict=True):
        np.testing.assert_array_equal(capped, complete[:limit])
