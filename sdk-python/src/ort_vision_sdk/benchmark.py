"""Latency and size of one model variant, measured through the SDK's own tasks.

FP16, INT8 and ``.ort`` copies of a model are only worth shipping if they beat
the original, and that depends on the hardware more than on the file. This
module measures one variant the way an application would run it: the task is
built over the file and ``predict()`` is timed stage by stage, preprocessing
and postprocessing included, not just the raw ``session.run``.

The numbers describe the machine that produced them. A desktop report is a
reference to put next to the measurement taken on the target device, never a
replacement for it: an ARM CPU, XNNPACK, NNAPI or CoreML can rank the same
variants in a different order.

Like :mod:`ort_vision_sdk.optimize` and :mod:`ort_vision_sdk.quantize`, this is
a build step. It needs nothing beyond the base install.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np

from ort_vision_sdk.core.providers import ProviderSpec
from ort_vision_sdk.core.session import OrtSession
from ort_vision_sdk.core.timing import STAGES, Stage
from ort_vision_sdk.io.image import ImageInput, load_image
from ort_vision_sdk.tasks.factory import TaskName, build_task


@dataclass(frozen=True)
class StageStats:
    """Latency percentiles over the measured runs, in milliseconds.

    Attributes:
        p50 (float): Median.
        p95 (float): 95th percentile.
    """

    p50: float
    p95: float


@dataclass(frozen=True)
class BenchmarkReport:
    """What :func:`benchmark_model` measured for one model file.

    Attributes:
        model (Path): The file that was measured.
        size_bytes (int): Size of that file. External data files are not
            counted.
        session_ms (float): Wall time of building the task, session included.
        stages (dict[Stage, StageStats]): Percentiles of each ``predict()``
            stage.
        total (StageStats): Percentiles of the per-run sum of the stages.
        runs (int): Number of measured ``predict()`` calls.
        providers (list[str]): Execution providers the session actually uses.
        ort_version (str): ``onnxruntime`` version that ran the measurement.
    """

    model: Path
    size_bytes: int
    session_ms: float
    stages: dict[Stage, StageStats]
    total: StageStats
    runs: int
    providers: list[str]
    ort_version: str


def benchmark_model(
    model: str | Path,
    images: Sequence[ImageInput],
    *,
    task: TaskName | None = None,
    runs: int = 50,
    warmup: int = 5,
    providers: list[ProviderSpec] | None = None,
) -> BenchmarkReport:
    """Time a model variant through the task that runs it.

    The images are decoded once, before any measurement, and then cycled, so
    the ``load`` stage reflects handing over an in-memory array, not reading or
    decoding a file.

    With ``task=None``, ``session_ms`` also includes the extra session opened to
    read the task from the metadata; pass ``task`` to time a single session
    creation.

    Args:
        model (str | Path): The ``.onnx`` or ``.ort`` file.
        images (Sequence[ImageInput]): Inputs, used in order and repeated as
            needed.
        task (TaskName | None): Task that runs the model. ``None`` (default)
            reads the ``task`` key from the model's metadata.
        runs (int): Measured ``predict()`` calls.
        warmup (int): Calls made before measuring, and discarded.
        providers (list[ProviderSpec] | None): Execution providers. ``None``
            (default) means ``["cpu"]``.

    Returns:
        BenchmarkReport: Size, session creation time and latency percentiles.

    Raises:
        ValueError: If ``images`` is empty, ``runs`` is below 1, ``warmup`` is
            negative, or the task cannot be determined.
        ImageLoadError: If an image cannot be decoded.
        ModelLoadError: If the task cannot load the model.
    """
    if len(images) == 0:
        raise ValueError("images must contain at least one image.")
    if runs < 1:
        raise ValueError(f"runs must be at least 1, got {runs}.")
    if warmup < 0:
        raise ValueError(f"warmup must be 0 or more, got {warmup}.")

    import onnxruntime

    path = Path(model)
    started = time.perf_counter()
    runner = build_task(path, task, providers=providers)
    session_ms = (time.perf_counter() - started) * 1000.0

    decoded = [load_image(image) for image in images]
    for index in range(warmup):
        runner.predict(decoded[index % len(decoded)])
    speeds = [runner.predict(decoded[index % len(decoded)])[0].speed for index in range(runs)]

    return BenchmarkReport(
        model=path,
        size_bytes=path.stat().st_size,
        session_ms=session_ms,
        stages={stage: _stats([speed[stage] for speed in speeds]) for stage in STAGES},
        total=_stats([sum(speed[stage] for stage in STAGES) for speed in speeds]),
        runs=runs,
        providers=list(cast(OrtSession, runner.session).raw.get_providers()),
        ort_version=onnxruntime.__version__,
    )


def _stats(values: list[float]) -> StageStats:
    """Reduce per-run durations to their percentiles.

    Args:
        values (list[float]): One duration per measured run, in milliseconds.

    Returns:
        StageStats: The p50 and p95 of ``values``.
    """
    p50, p95 = np.percentile(values, [50, 95])
    return StageStats(p50=float(p50), p95=float(p95))
