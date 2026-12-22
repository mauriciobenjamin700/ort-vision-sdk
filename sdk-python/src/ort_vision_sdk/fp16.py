"""Float16 conversion that keeps the model's inputs and outputs in float32.

FP16 halves the weights and is one of the variants worth measuring on the
target device — whether it is also faster depends on the execution provider,
since a CPU without half-precision kernels casts back to float32 and pays for
it. The conversion passes ``keep_io_types=True``: ONNX Runtime's converter adds
``Cast`` nodes at the edges, so every task feeds and reads exactly the tensors
it did before, and the converted model is a drop-in replacement for the
original in either SDK. Without it the graph would declare float16 inputs and
any caller outside these SDKs, feeding float32, would be rejected.

Like :mod:`ort_vision_sdk.optimize` and :mod:`ort_vision_sdk.quantize`, this is
a build step. It needs the ``[mobile]`` extra, because ONNX Runtime's float16
converter imports ``onnx``; running the converted model needs nothing beyond
the base install.
"""

from __future__ import annotations

from pathlib import Path


def _is_fp16(model: Path) -> bool:
    """Tell whether a model is already in half precision.

    An export with ``half=True`` may keep float32 inputs and outputs, so the
    initializers are checked as well as the graph's edges. Weights stored in
    external files are not read.

    Args:
        model (Path): The ``.onnx`` file. ``onnx`` must be installed.

    Returns:
        bool: ``True`` if any initializer, graph input or graph output is
        float16.
    """
    import onnx

    graph = onnx.load(str(model), load_external_data=False).graph
    half = onnx.TensorProto.FLOAT16
    return any(tensor.data_type == half for tensor in graph.initializer) or any(
        value.type.tensor_type.elem_type == half for value in [*graph.input, *graph.output]
    )


def convert_to_fp16(model: str | Path, output: str | Path) -> Path:
    """Write a float16 copy of a model with float32 inputs and outputs.

    Weights and activations become float16; the metadata (``task``, ``names``
    and the SDK's marks) is carried over. Validate the converted model on your
    own data before shipping it.

    Args:
        model (str | Path): Source FP32 ``.onnx`` file.
        output (str | Path): Where to write the converted model. Missing parent
            directories are created; an existing file is overwritten.

    Returns:
        Path: ``output``, as a :class:`~pathlib.Path`.

    Raises:
        FileNotFoundError: If ``model`` does not exist.
        ImportError: If the ``[mobile]`` extra is not installed.
        ValueError: If ``model`` is already FP16. Nothing is written.
    """
    source = Path(model)
    if not source.is_file():
        raise FileNotFoundError(f"Model not found: {source}")
    try:
        import onnx
        from onnxruntime.transformers.float16 import convert_float_to_float16
    except ImportError as exc:
        raise ImportError(
            "convert_to_fp16 needs ONNX Runtime's float16 converter, which imports onnx. "
            'Install it with: pip install "ort-vision-sdk[mobile]"'
        ) from exc

    if _is_fp16(source):
        raise ValueError(f"{source.name} is already FP16; convert_to_fp16 needs an FP32 export.")

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    converted = convert_float_to_float16(onnx.load(str(source)), keep_io_types=True)
    onnx.save(converted, str(destination))
    return destination
