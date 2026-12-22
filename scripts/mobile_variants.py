r"""Build and measure the model variants a mobile team compares on device.

From a single FP32 export this writes four ``.onnx`` variants — as exported,
pre-optimized, INT8 and FP16 — plus the ``.ort`` copy of each (``fixed`` style,
for ORT Mobile) and its ``required_operators`` config, then times all eight on
this machine:

.. code-block:: bash

    PYTHONPATH=sdk-python/src sdk-python/.venv/bin/python scripts/mobile_variants.py \
        --model path/to/yolo11n-seg.onnx --image path/to/frame.jpg \
        --calibration path/to/calibration_images/

Everything lands in ``bench/mobile/<set>/`` (``default`` without ``--set``),
which git ignores. The comparison table goes to stdout and ``report.json``
keeps the full per-stage numbers, to sit next to the ones measured on the
phone. They describe this machine's CPU, not the device's.

Quantization, FP16 conversion and ``.ort`` export need ``onnx`` (the
``[quantize]`` and ``[mobile]`` extras, or the dev environment).

Calibration quality decides INT8 accuracy, not this script: point
``--calibration`` at a few dozen images from the deployment distribution. With
no ``--calibration``, the benchmark image alone is used — fine for timing,
meaningless for accuracy.

When the source is already an FP16 export (Ultralytics ``half=True``), the INT8
and FP16 variants are reported on stderr as skipped and left out of the table:
start from FP32 to compare all four. Any other failure ends the run.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

from ort_vision_sdk import (
    BenchmarkReport,
    benchmark_model,
    convert_to_fp16,
    export_ort,
    optimize_model,
    quantize_model,
)
from ort_vision_sdk.fp16 import _is_fp16
from ort_vision_sdk.quantize import QuantizeTask
from prepare_browser_bench import calibration_images

OUTPUT = Path(__file__).resolve().parent.parent / "bench" / "mobile"
HEADER = ("variant", "size KB", "session ms", "inference p50/p95", "total p50/p95")


def positive_int(text: str) -> int:
    """Parse a command line value that must be at least 1.

    Args:
        text: The raw argument.

    Returns:
        The integer.

    Raises:
        argparse.ArgumentTypeError: If ``text`` is not an integer of 1 or more.
    """
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be an integer of 1 or more, got {text!r}")
    return value


def build_variants(
    model: Path,
    output: Path,
    calibration: list[Path],
    task: QuantizeTask | None,
) -> tuple[list[Path], dict[str, str]]:
    """Write every ``.onnx`` variant and its ``.ort`` copy.

    An FP16 source cannot be quantized or converted to FP16 again, so those two
    variants are skipped for it, and files an earlier run left under their
    names are removed so none of them reaches a device. Any other failure
    propagates.

    Args:
        model: The ``.onnx`` export.
        output: Directory the files are written into.
        calibration: Images that calibrate the INT8 variant.
        task: Task whose preprocessing calibrates it; ``None`` reads the
            model's metadata.

    Returns:
        The model files, each ``.onnx`` followed by its ``.ort`` copy, and the
        reason for each skipped variant.
    """
    base = output / "model.onnx"
    shutil.copyfile(model, base)
    builders: dict[str, Callable[[Path], Path]] = {
        "model": lambda path: path,
        "model.opt": lambda path: optimize_model(base, path),
        "model.int8": lambda path: quantize_model(base, path, calibration, task=task),
        "model.fp16": lambda path: convert_to_fp16(base, path),
    }
    skipped: dict[str, str] = {}
    if _is_fp16(base):
        for name in ("model.int8", "model.fp16"):
            del builders[name]
            skipped[name] = "source model is already FP16"
            for suffix in (".onnx", ".ort", ".required_operators.config"):
                (output / f"{name}{suffix}").unlink(missing_ok=True)
    files: list[Path] = []
    for name, build in builders.items():
        variant = build(output / f"{name}.onnx")
        files += [variant, export_ort(variant, variant.with_suffix(".ort"), style="fixed").model]
    return files, skipped


def format_table(reports: list[BenchmarkReport]) -> str:
    """Render the comparison table.

    Args:
        reports: One report per variant, in the order they are listed.

    Returns:
        The table, one line per variant under a header, columns aligned.
    """
    rows = [HEADER] + [
        (
            report.model.name,
            f"{report.size_bytes / 1024:.1f}",
            f"{report.session_ms:.1f}",
            f"{report.stages['inference'].p50:.2f}/{report.stages['inference'].p95:.2f}",
            f"{report.total.p50:.2f}/{report.total.p95:.2f}",
        )
        for report in reports
    ]
    widths = [max(len(row[column]) for row in rows) for column in range(len(HEADER))]
    return "\n".join(
        " | ".join(
            cell.ljust(width) if column == 0 else cell.rjust(width)
            for column, (cell, width) in enumerate(zip(row, widths, strict=True))
        )
        for row in rows
    )


def write_report(reports: list[BenchmarkReport], skipped: dict[str, str], path: Path) -> None:
    """Save the measurements as JSON.

    Args:
        reports: One report per variant; all come from the same runtime.
        skipped: Reason for each variant that could not be built.
        path: File to write: ``ort_version``, one entry per report under
            ``reports``, and ``skipped``.
    """
    payload = {
        "ort_version": reports[0].ort_version,
        "reports": [dataclasses.asdict(report) for report in reports],
        "skipped": skipped,
    }
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, write every variant, measure it and print the table.

    Args:
        argv: Argument list; ``None`` reads ``sys.argv``.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--model", type=Path, required=True, help="FP32 .onnx export")
    parser.add_argument("--image", type=Path, required=True, help="image the benchmark predicts on")
    parser.add_argument(
        "--calibration", type=Path, default=None, help="directory of calibration images"
    )
    parser.add_argument("--set", default="default", help="write into bench/mobile/<set>/")
    parser.add_argument(
        "--runs", type=positive_int, default=50, help="measured predict() calls per variant"
    )
    parser.add_argument("--task", choices=["detect", "segment", "classify"], default=None)
    args = parser.parse_args(argv)

    calibration = calibration_images(args.calibration, args.image)
    output = OUTPUT / args.set
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").unlink(missing_ok=True)
    files, skipped = build_variants(args.model, output, calibration, args.task)
    reports = [
        benchmark_model(path, [args.image], task=args.task, runs=args.runs) for path in files
    ]
    write_report(reports, skipped, output / "report.json")
    for name, reason in skipped.items():
        print(f"skipped {name}: {reason}", file=sys.stderr)
    print(format_table(reports))
    return 0


if __name__ == "__main__":
    sys.exit(main())
