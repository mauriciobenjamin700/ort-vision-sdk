"""Conversion of ``.onnx`` models to the ORT format that ORT Mobile loads.

ORT Mobile — the reduced ONNX Runtime build that native Android and iOS apps
ship — reads models in the ``.ort`` flatbuffer format. :func:`export_ort`
drives ONNX Runtime's own converter
(``onnxruntime.tools.convert_onnx_models_to_ort``) in-process and returns the
``.ort`` file together with its ``required_operators`` config, the operator
list a custom minimal build is compiled against.

Two optimization styles are offered, matching the converter's:

- ``"fixed"`` applies the graph optimizations at conversion time. It suits the
  CPU execution provider (XNNPACK included), where the device would apply the
  same optimizations anyway.
- ``"runtime"`` records the optimizations so the device reapplies them after
  NNAPI or CoreML have claimed their nodes. Fused ``com.microsoft`` nodes
  produced ahead of time would otherwise fall back to the CPU.

A ``"fixed"`` conversion of an FP16 source does not produce an FP16 model: the
``.ort`` comes out with float32 weights and ``Cast`` nodes, about twice the size
of the FP16 ``.onnx``. The likely cause is that the optimizers run against the
kernels of the converting machine's CPU, which on x86 has no FP16 ``Conv``. To
compare FP16 on a device, use the ``.onnx``; the ``"runtime"`` style was not
measured with FP16 sources.

There is no ``level`` parameter. The converter reads the optimization level
only from the ``ORT_CONVERT_ONNX_MODELS_TO_ORT_OPTIMIZATION_LEVEL`` environment
variable, which is global to the process; setting it here would not be thread
safe. The converter's default, ``"all"``, is portable for any target other
than ``amd64``. A level set in the caller's environment is honoured: the
converter then renames its outputs (``model.basic.ort``), and they are still
found and moved to the requested paths.

The target platform is always ``"arm"``. Its only effect is to enable
``session.qdqisint8allowed``, which changes QDQ (INT8) models alone, so an INT8
``.ort`` measured on a desktop carries the QDQ handling tuned for ARM.

The ORT runtime that loads the file should be at least as new as the converter
that wrote it; converting with the application's own ``onnxruntime`` version is
the recommended way to meet that. Like :mod:`ort_vision_sdk.fp16`, this is a build step that needs
the ``[mobile]`` extra, because the converter imports ``onnx``. The model's
metadata (``task``, ``names``, ``imgsz`` and the SDK's marks) is carried into
the ``.ort`` file.
"""

from __future__ import annotations

import contextlib
import io
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

OrtOptimizationStyle = Literal["fixed", "runtime"]
"""Where graph optimizations happen: at conversion (``fixed``) or on device (``runtime``)."""

_RUNTIME_MARKER = "with_runtime_opt"


@dataclass(frozen=True)
class OrtExport:
    """The files :func:`export_ort` writes.

    Attributes:
        model (Path): The ``.ort`` model.
        operators_config (Path): The ``required_operators`` config next to it,
            listing the operators a minimal ORT build must include.
    """

    model: Path
    operators_config: Path


def _pick(directory: Path, pattern: str, style: OrtOptimizationStyle) -> Path:
    """Select the single converter output of ``style`` matching ``pattern``.

    The runtime style marks its files with ``with_runtime_opt``, and some ORT
    versions emit the fixed-style files alongside them, so the marker decides
    which file belongs to the requested style. Names are otherwise matched by
    glob, because an optimization level set through the environment inserts
    its name into them.

    Args:
        directory (Path): The converter's output directory.
        pattern (str): Glob for the kind of file (``*.ort`` or ``*.config``).
        style (OrtOptimizationStyle): The requested style.

    Returns:
        Path: The matching file.

    Raises:
        RuntimeError: If the converter did not produce exactly one match.
    """
    wanted = style == "runtime"
    matches = [path for path in directory.glob(pattern) if (_RUNTIME_MARKER in path.name) == wanted]
    if len(matches) != 1:
        found = sorted(path.name for path in directory.iterdir())
        raise RuntimeError(
            f"Expected one {pattern} file for style {style!r} from the ORT converter, "
            f"found {found}."
        )
    return matches[0]


def export_ort(
    model: str | Path,
    output: str | Path,
    *,
    style: OrtOptimizationStyle = "fixed",
) -> OrtExport:
    """Convert an ``.onnx`` model to the ORT format for ORT Mobile.

    The input is copied into a private temporary directory under a fixed name
    before conversion: the runtime style writes scratch files next to its
    input, and the converter skips files named ``*.optimized.onnx``, so the
    caller's file name never reaches it. The converter's ``print`` output is
    kept off stdout; the logging its imports configure may still reach stderr.
    That redirection swaps the process-wide ``sys.stdout``, so do not call this
    function while other threads are writing to stdout.

    Args:
        model (str | Path): Source ``.onnx`` file.
        output (str | Path): Where to write the ``.ort`` model; it must end in
            ``.ort``, which also keeps it from overwriting ``model``. The operators
            config is written next to it as
            ``<output without suffix>.required_operators.config``. Missing
            parent directories are created; existing files are overwritten.
        style (OrtOptimizationStyle): ``"fixed"`` (default) to optimize at
            conversion time, ``"runtime"`` to let the device optimize after
            NNAPI/CoreML partitioning.

    Returns:
        OrtExport: The paths of the ``.ort`` model and its operators config.

    Raises:
        FileNotFoundError: If ``model`` does not exist.
        ValueError: If ``model`` is not an ``.onnx`` file, ``output`` is an
            existing directory or does not end in ``.ort``, or ``style`` is not
            ``"fixed"`` or ``"runtime"``.
        ImportError: If the ``[mobile]`` extra is not installed.
        RuntimeError: If the converter does not produce the expected files.
    """
    source = Path(model)
    if not source.is_file():
        raise FileNotFoundError(f"Model not found: {source}")
    if source.suffix.lower() != ".onnx":
        raise ValueError(f"export_ort converts .onnx models, got {source.name}.")
    destination = Path(output)
    if destination.is_dir():
        raise ValueError(f"output must be a .ort file path, got the directory {destination}.")
    if destination.suffix.lower() != ".ort":
        raise ValueError(f"output must end in .ort, got {destination.name}.")
    if style not in get_args(OrtOptimizationStyle):
        raise ValueError(f"style must be 'fixed' or 'runtime', got {style!r}.")
    try:
        import onnx  # noqa: F401
        from onnxruntime.tools.convert_onnx_models_to_ort import (
            OptimizationStyle,
            convert_onnx_models_to_ort,
        )
    except ImportError as exc:
        raise ImportError(
            "export_ort needs ONNX Runtime's ORT format converter, which imports onnx. "
            'Install it with: pip install "ort-vision-sdk[mobile]"'
        ) from exc

    config = destination.with_suffix(".required_operators.config")
    optimization = OptimizationStyle.Fixed if style == "fixed" else OptimizationStyle.Runtime
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        inputs = work / "in"
        produced = work / "out"
        inputs.mkdir()
        staged = inputs / "model.onnx"
        shutil.copyfile(source, staged)
        with contextlib.redirect_stdout(io.StringIO()):
            convert_onnx_models_to_ort(
                staged,
                output_dir=produced,
                optimization_styles=[optimization],
                target_platform="arm",
            )
        ort_file = _pick(produced, "*.ort", style)
        config_file = _pick(produced, "*.config", style)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(ort_file, destination)
        shutil.move(config_file, config)
    return OrtExport(model=destination, operators_config=config)
