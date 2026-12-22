"""Build the right task for a model, reading which one from its metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from ort_vision_sdk.core.providers import ProviderSpec
from ort_vision_sdk.tasks.classifier import Classifier
from ort_vision_sdk.tasks.detector import Detector
from ort_vision_sdk.tasks.segmenter import Segmenter

TaskName = Literal["detect", "segment", "classify"]
"""Name of a single-model vision task, as Ultralytics spells it in metadata."""


def build_task(
    model: str | Path,
    task: TaskName | None = None,
    *,
    providers: list[ProviderSpec] | None = None,
) -> Detector | Segmenter | Classifier:
    """Construct the task that runs ``model``.

    Args:
        model (str | Path): The ``.onnx`` model.
        task (TaskName | None): Requested task. ``None`` (default) reads the
            ``task`` key from the model's metadata.
        providers (list[ProviderSpec] | None): Execution providers for the
            task's session. ``None`` (default) means ``["cpu"]``.

    Returns:
        Detector | Segmenter | Classifier: The task built over ``model``.

    Raises:
        ValueError: If the task cannot be determined or is not one of
            ``"detect"``, ``"segment"``, ``"classify"``.
    """
    path = Path(model)
    if task is None:
        import onnxruntime as ort

        metadata = (
            ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            .get_modelmeta()
            .custom_metadata_map
        )
        declared = metadata.get("task")
        if declared not in ("detect", "segment", "classify"):
            raise ValueError(
                f"Cannot tell which preprocessing {path.name} expects: its metadata has "
                f"task={declared!r}. Pass task='detect', 'segment' or 'classify'."
            )
        task = declared
    selected: list[ProviderSpec] = ["cpu"] if providers is None else providers
    if task == "classify":
        return Classifier(path, providers=selected)
    if task == "detect":
        return Detector(path, providers=selected)
    if task == "segment":
        return Segmenter(path, providers=selected)
    raise ValueError(f"task must be 'detect', 'segment' or 'classify', got {task!r}.")
