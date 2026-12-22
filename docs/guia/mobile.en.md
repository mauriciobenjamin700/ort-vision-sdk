# Native mobile (.ort)

Android and iOS apps usually run models through **ORT Mobile**, and ORT Mobile
has a format of its own: `.ort`. The question that comes up right away is:
*does swapping the `.onnx` for the `.ort` make the app faster?*

This guide shows how to generate the files, measure the variants and take **the
same files** to the device, which is where the answer is.

You will, in order:

1. convert a model with `export_ort`;
2. measure it with `benchmark_model`;
3. generate the whole matrix with `make mobile-variants`;
4. load the files on the phone.

!!! info "The SDK does not run inside the native app"
    It is the **build** tool (it generates the files) and the **reference**
    (it measures on your computer). On the device, the `.ort` is loaded by the
    native library your app already uses.

## When `.ort` helps

| Situation | What `.ort` brings |
| --- | --- |
| Reduced (*minimal*) ONNX Runtime build | It is the format that build loads, and the way to a smaller binary. |
| Start-up time | The session tends to be created faster, because the graph comes prepared. |
| Inference latency | **Do not assume a gain.** Measure on the device. |

An app with the full ONNX Runtime build loads both formats, so you can compare
`.onnx` and `.ort` side by side without recompiling ONNX Runtime.

## Installing

```bash
pip install "ort-vision-sdk[mobile]"
```

The extra brings `onnx`, which ONNX Runtime's official converter imports. It is
a build-time dependency only.

## Converting a model

```python
from ort_vision_sdk import export_ort

exported = export_ort("detector.onnx", "mobile/detector.ort")

print(exported.model)             # mobile/detector.ort
print(exported.operators_config)  # mobile/detector.required_operators.config
```

You get **two files**:

- the `.ort`, which goes into the app. The model's metadata (`task`, `names` and
  the SDK's marks) goes with it;
- the `.required_operators.config`, the list of operators the model uses. It is
  only for whoever compiles a reduced ONNX Runtime (the build's
  `--include_ops_by_config` option), which then includes just what is needed.
  With the full build, ignore it.

### `fixed` or `runtime`

```python
from ort_vision_sdk import export_ort

export_ort("detector.onnx", "cpu/detector.ort", style="fixed")
export_ort("detector.onnx", "nnapi/detector.ort", style="runtime")
```

| `style` | When the optimizations happen | Use when the app runs on |
| --- | --- | --- |
| `"fixed"` (default) | at conversion | CPU, XNNPACK included |
| `"runtime"` | on the device, after the accelerator picks its nodes | **NNAPI** or **CoreML** |

With `fixed`, the conversion can fuse operators into versions only the CPU
runs. For NNAPI and CoreML, use `runtime`.

!!! note "Why there is no `level` parameter"
    ONNX Runtime's converter only reads the optimization level from a
    process-global environment variable, and changing it from inside the SDK
    would not be thread safe; the converter's default (`all`) applies.

### The runtime version has to keep up

!!! warning "Convert with the app's ONNX Runtime version"
    The converter is the `onnxruntime` installed on your machine. The
    recommendation is to install there the same version the app uses, in a
    separate virtual environment for the conversion:

    ```bash
    pip install "ort-vision-sdk[mobile]" "onnxruntime==1.24.1"
    ```

    Replace `1.24.1` with your app's version (the SDK requires `>=1.17.0`). This
    removes one source of variation between what you measure and what the app
    loads. To check what is installed:

    ```python
    import onnxruntime

    print(onnxruntime.__version__)
    ```

    The official compatibility guarantee is a different thing, and still holds:
    the runtime that loads the `.ort` should be **equal to or newer** than the
    one that converted it.

    In a desktop test, ONNX Runtime 1.24.1 (full build) loaded `.ort` files
    converted with 1.28. The ORT Mobile loader for Android and iOS was **not**
    tested, so do not count on that in the app. If the `.ort` does not load on
    the device, check the version before blaming the format.

Each symbol is detailed in the
[API reference](../referencia/python.md#offline-graph-optimization).

## Measuring with `benchmark_model`

```python
from ort_vision_sdk import benchmark_model, export_ort

exported = export_ort("classifier.onnx", "classifier.ort")

for path in ("classifier.onnx", exported.model):
    report = benchmark_model(path, ["photo.jpg"], runs=50)
    print(
        report.model.name,
        f"{report.size_bytes / 1024:.1f} KB",
        f"session {report.session_ms:.1f} ms",
        f"inference p50 {report.stages['inference'].p50:.2f} ms",
        f"total p95 {report.total.p95:.2f} ms",
    )
```

The measurement goes through the task itself, pre- and postprocessing included,
and the task is read from the model's metadata. If your `.onnx` does not declare
`task`, pass `task="classify"`, `"detect"` or `"segment"`.

!!! info "`session_ms` is not the app's cold start"
    It is the median of `session_runs` creations (5 by default), made **after**
    one warm-up creation that is not timed. It serves to compare variants with
    each other. The app's first launch pays costs this number does not include.

## The whole matrix: `make mobile-variants`

Comparing only `.onnx` and `.ort` is half the story: offline optimization, INT8
and FP16 change the result too. The repository has a target that generates all
of it at once, from a **single** FP32 model.

It is part of the repository, not of the package installed by `pip`:

```bash
git clone https://github.com/mauriciobenjamin700/ort-vision-sdk
cd ort-vision-sdk
uv venv sdk-python/.venv
uv pip install --python sdk-python/.venv/bin/python -e "sdk-python[mobile,quantize]"

make mobile-variants MODEL=path/detector.onnx IMAGE=path/photo.jpg \
    CALIBRATION=path/calibration/ SET=detector
```

| Variable | What it is for |
| --- | --- |
| `MODEL` | The FP32 `.onnx` export (required). |
| `IMAGE` | The image used in the measurement (required). |
| `CALIBRATION` | Directory of images that calibrate INT8. |
| `SET` | Name of the output directory (`default` if omitted). |
| `TASK` | `detect`, `segment` or `classify`, if the metadata does not say. |
| `RUNS` | How many `predict()` calls to measure (50). |

!!! warning "Calibration decides INT8 accuracy"
    Without `CALIBRATION`, only `IMAGE` calibrates the model: fine for timing,
    it says nothing about accuracy. Use a few dozen images like the production
    ones, and validate accuracy before shipping.

The output lands in `bench/mobile/<set>/`:

```text
bench/mobile/detector/
├── model.onnx          model.ort          # as exported
├── model.opt.onnx      model.opt.ort      # optimized offline
├── model.int8.onnx     model.int8.ort     # quantized
├── model.fp16.onnx     model.fp16.ort     # half precision
├── model*.required_operators.config       # one per .ort
└── report.json                            # ORT version, measurements, skipped
```

The comparison table is printed to the terminal, and `report.json` keeps the
per-stage numbers. The matrix's `.ort` files use the `fixed` style (CPU); for
NNAPI/CoreML, call `export_ort(..., style="runtime")` yourself.

!!! warning "`model.fp16.ort` is not an FP16 variant"
    A `fixed`-style `.ort` generated from an FP16 source ends up with **FP32
    weights and `Cast` nodes**, at about twice the size of the FP16 `.onnx`. On
    a classifier, `model.fp16.onnx` was 3.1 MB and `model.fp16.ort` 6.3 MB (the
    FP32 `model.ort`, 6.2 MB); on a detector, 5.4 MB became 10.9 MB (FP32:
    10.7 MB). The likely cause: the `fixed` conversion runs the optimizations
    with the CPU kernels of the x86 machine, which has no FP16 `Conv`. ONNX
    Runtime then inserts the `Cast` nodes and constant folding stores the
    weights as FP32.

    To compare FP16 on the device, use `model.fp16.onnx` (or an `.ort` built
    with `style="runtime"`, which was not measured here).

!!! tip "Start from an FP32 export"
    If the model is already FP16 (Ultralytics `half=True`), it cannot be
    quantized or converted again. The INT8 and FP16 variants are skipped with
    the notice `source model is already FP16`, and you compare only four files.
    See [Half precision](meia-precisao.md).

## Taking them to the device

Copy into the app **the same files** that were measured. In a Flutter app that
is usually the assets folder; for a quick test on Android:

```bash
adb push bench/mobile/detector/. /data/local/tmp/models/
```

For the comparison to count:

- use a **physical device**, in a release build;
- keep the same execution provider, thread count and image across all variants;
- measure session creation apart from inference, and discard the first runs;
- compare the `run` time with the `inference` column, not with `total`: the
  app's preprocessing is not the SDK's.

## Desktop numbers do not decide

!!! warning "The mobile answer only comes from the device"
    Your computer's table shows how the variants behave **on that CPU**. ARM,
    XNNPACK, NNAPI and CoreML can rank the same files differently.

To show how much care that takes, here is **one** measurement, on an x86 desktop
(CPU, ORT 1.28.0, 50 runs), with an FP32 detector. It is a data point, not a
verdict on phones:

| File | Size (KB) | Session (ms) | Inference p50 (ms) |
| --- | ---: | ---: | ---: |
| `model.onnx` | 10356 | 18.7 | 17.80 |
| `model.ort` | 10448 | 7.1 | 22.21 |
| `model.int8.onnx` | 3122 | 46.7 | 8.74 |
| `model.int8.ort` | 3355 | 13.1 | 8.43 |

What showed up across the four model sets measured:

- the `.ort` session was created **faster**;
- non-INT8 `.ort` files inferred **about 25% to 55% slower** than the matching
  `.onnx`; INT8 was on par;
- the `.ort` generated from an FP16 source was about **twice the size**,
  because the weights go back to FP32.

Part of the inference gap belongs to the desktop itself: when loading an `.onnx`
on x86, ONNX Runtime applies layout optimizations specific to that CPU, which
the `.ort` (converted for ARM) does not carry. On the FP32 models, the `.onnx`
loaded without them (`extended` level) took practically the same time as the
`.ort`. On a phone that math is different, and only measuring there answers it.

## Recap

- `export_ort` writes the `.ort` and the `.required_operators.config`; `fixed`
  for CPU, `runtime` for NNAPI/CoreML.
- Convert with the **same** ONNX Runtime version as the app; the official
  guarantee is that the app's runtime is **equal to or newer** than the one that
  converted.
- `benchmark_model` measures through the task; `session_ms` is warmed-up
  creation, not cold start.
- `make mobile-variants` generates and measures the matrix in
  `bench/mobile/<set>/`.
- Take the same files to the device and decide by the number there. 📱
