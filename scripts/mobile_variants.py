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

A variant that cannot be built from the source is reported on stderr and left
out of the table. That is what happens to INT8 and FP16 when the source is
already an FP16 export (Ultralytics ``half=True``): start from FP32.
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
from ort_vision_sdk.quantize import QuantizeTask
from prepare_browser_bench import calibration_images

OUTPUT = Path(__file__).resolve().parent.parent / "bench" / "mobile"
HEADER = ("variant", "size KB", "session ms", "inference p50/p95", "total p50/p95")


def build_variant(name: str, output: Path, build: Callable[[Path], Path]) -> list[Path] | str:
    """Write one ``.onnx`` variant and its ``.ort`` copy, or say why it cannot.

    A conversion can fail for a source it does not apply to, and it may leave
    an invalid model behind. ONNX Runtime loads the variant while exporting the
    ``.ort`` copy, so that step is what exposes it. The files of a failed
    variant are removed, so none of them reaches a device.

    Args:
        name: File stem of the variant, such as ``model.int8``.
        output: Directory the files are written into.
        build: Writes the ``.onnx`` variant to the path it is given and returns
            that path.

    Returns:
        The ``.onnx`` and ``.ort`` paths, or the reason the variant was skipped.

    Raises:
        ImportError: If an extra needed by a conversion is missing.
    """
    onnx_path = output / f"{name}.onnx"
    ort_path = onnx_path.with_suffix(".ort")
    try:
        return [build(onnx_path), export_ort(onnx_path, ort_path, style="fixed").model]
    except ImportError:
        raise
    except Exception as error:
        for path in (onnx_path, ort_path, onnx_path.with_suffix(".required_operators.config")):
            path.unlink(missing_ok=True)
        return str(error)


def build_variants(
    model: Path,
    output: Path,
    calibration: list[Path],
    task: QuantizeTask | None,
) -> tuple[list[Path], dict[str, str]]:
    """Write every ``.onnx`` variant and its ``.ort`` copy.

    The exported model itself must load and convert; the three derived
    variants are each skipped when they cannot be built from it.

    Args:
        model: The FP32 ``.onnx`` export.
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
    files = [base, export_ort(base, base.with_suffix(".ort"), style="fixed").model]
    builders: dict[str, Callable[[Path], Path]] = {
        "model.opt": lambda path: optimize_model(base, path),
        "model.int8": lambda path: quantize_model(base, path, calibration, task=task),
        "model.fp16": lambda path: convert_to_fp16(base, path),
    }
    skipped: dict[str, str] = {}
    for name, build in builders.items():
        result = build_variant(name, output, build)
        if isinstance(result, str):
            skipped[name] = result
        else:
            files.extend(result)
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
    parser.add_argument("--runs", type=int, default=50, help="measured predict() calls per variant")
    parser.add_argument("--task", choices=["detect", "segment", "classify"], default=None)
    args = parser.parse_args(argv)

    calibration = calibration_images(args.calibration, args.image)
    output = OUTPUT / args.set
    output.mkdir(parents=True, exist_ok=True)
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
