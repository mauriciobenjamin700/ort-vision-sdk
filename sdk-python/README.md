# ort-vision-sdk

[![PyPI](https://img.shields.io/pypi/v/ort-vision-sdk.svg)](https://pypi.org/project/ort-vision-sdk/)
[![Python](https://img.shields.io/pypi/pyversions/ort-vision-sdk.svg)](https://pypi.org/project/ort-vision-sdk/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/mauriciobenjamin700/ort-vision-sdk/blob/main/LICENSE)

> **Documentation / Docs (bilingual):**
> [Português (BR)](https://mauriciobenjamin700.github.io/ort-vision-sdk/) ·
> [English (US)](https://mauriciobenjamin700.github.io/ort-vision-sdk/en/) —
> use the PT-BR / EN-US selector at the top of the site to switch language.

A high-level Python SDK for computer-vision inference on top of [ONNX Runtime](https://onnxruntime.ai/).

`ort-vision-sdk` wraps the low-level `InferenceSession` API behind task-oriented classes — `Classifier`, `Detector`, `Segmenter` — that handle preprocessing, execution-provider selection, and postprocessing for you. You go from a raw image (path, bytes, NumPy array, or PIL image) to a typed result in **one call**, with an output shape that matches the [Ultralytics](https://docs.ultralytics.com/) idiom (`boxes.xyxy`, `cls`, `conf`, `names`, ...) so existing code ports over with minimal edits.

```python
from ort_vision_sdk import Detector

det = Detector("yolov8n.onnx")           # any anchor-free YOLO export (v8/v9/v10/v11/v12)
result = det.predict("street.jpg")[0]    # list[DetectionResults], length 1 per image
print(result.boxes.xyxy)                 # (N, 4) float64 array, original-image pixels
print(result.boxes.cls, result.boxes.conf)
for d in result:                          # per-instance dataclasses
    print(d.name, d.conf, d.box.xyxy)
```

---

## Why this SDK

Using `onnxruntime` directly means you have to:

- pick and configure execution providers (CPU / CUDA / TensorRT / ...),
- letterbox / resize / normalize / `to_chw` / batch your image,
- decode the model output (anchor grids, NMS, mask prototypes),
- map boxes back from the letterboxed input to the original image,
- resolve class indices to human-readable labels,
- repeat all of the above per task family.

`ort-vision-sdk` does all of that and gives you a typed, dataclass-based result. The internals are explicit and overridable — you can pass your own `mean` / `std`, `input_size`, `conf_threshold`, `iou_threshold`, `providers`, or a pre-built `ort.SessionOptions`.

## What's in the box

| Task             | Class        | Models supported                                                              |
| ---------------- | ------------ | ----------------------------------------------------------------------------- |
| Classification   | `Classifier` | Any ONNX classifier with output shape `(1, num_classes)` (torchvision-style)  |
| Object detection | `Detector`   | Anchor-free YOLO heads: v8, v9, v10, v11, v12, v26 (`(1, 4 + nc, N)`)         |
| Inst. seg.       | `Segmenter`  | YOLO seg heads: v8-seg, v11-seg, v26-seg (`(1, 4 + nc + nm, N)` + prototypes) |
| Detect → classify | `DetectClassify` | A detector and a classifier **fused into one `.onnx`** by `ort_vision_sdk.compose` |

All three return the same envelope shape — a `list[Results]` of length 1 per image — so you can switch between tasks without rewriting your downstream code.

## Installation

```bash
pip install ort-vision-sdk             # CPU only (default)
pip install "ort-vision-sdk[gpu]"      # adds onnxruntime-gpu for CUDA / TensorRT
pip install "ort-vision-sdk[opencv]"   # adds OpenCV image backend
pip install "ort-vision-sdk[compose]"  # adds onnx, to fuse models into one pipeline
pip install "ort-vision-sdk[quantize]" # adds onnx, to quantize models to INT8
pip install "ort-vision-sdk[mobile]"   # adds onnx, to convert models to FP16 and to .ort
pip install "ort-vision-sdk[dev]"      # ruff, mypy, pytest, build, twine
```

Requires Python **3.11+**.

---

## Quick start

### Classification

```python
from ort_vision_sdk import Classifier

clf = Classifier(
    "resnet50.onnx",
    labels="imagenet_labels.txt",   # one class per line, or pass a list/dict;
                                    # omit it to use the model's own `names`
    input_size=(224, 224),          # optional — the graph's own size wins
    apply_softmax=True,             # set False if your model already outputs probs
)

results = clf.predict("dog.jpg")
r = results[0]

print(r.cls, r.conf, r.name)        # top-1 — Ultralytics-style
print(r.probs.top5)                 # array of top-5 class indices
print(r.probs.top5conf)             # corresponding probabilities
print(r.probabilities[:5])          # tuple of ClassProbability dataclasses
```

### Object detection

```python
from ort_vision_sdk import Detector

det = Detector(
    "yolov8n.onnx",
    labels="coco",                   # omit it to use the model's own `names`,
                                     # falling back to the 80-class COCO preset
    input_size=(640, 640),           # optional — the graph's own size wins
    conf_threshold=0.25,
    iou_threshold=0.45,
)

result = det.predict("street.jpg")[0]

# Bulk numpy view — Ultralytics' Boxes interface
print(result.boxes.xyxy.shape)       # (N, 4) absolute pixels
print(result.boxes.xywhn)            # (N, 4) normalized (cx, cy, w, h)
print(result.boxes.cls)              # (N,) int64
print(result.boxes.conf)             # (N,) float64
print(result.boxes.data)             # (N, 6) [x1, y1, x2, y2, conf, cls]

# Per-instance dataclasses
for d in result:
    print(d.name, d.conf, d.box.xyxy)
    # d.cropped_image is an HWC uint8 RGB ndarray of the box crop
```

### Fused detect → classify pipeline

Chaining a detector into a classifier normally costs two sessions, two model
loads, and a Python round trip per crop. `ort_vision_sdk.compose` rewrites both
models into a **single graph** — detector, crop-and-resize bridge, classifier —
so it is one file, one session, and the crops never leave the runtime.

```python
from ort_vision_sdk.compose import fuse_detect_classify   # needs the [compose] extra

fuse_detect_classify("yolov8n.onnx", "resnet18.onnx", "pipeline.onnx", max_detections=20)
```

```python
from ort_vision_sdk import DetectClassify                 # runtime needs no extra

pipeline = DetectClassify("pipeline.onnx")
for d in pipeline.predict("flock.jpg")[0]:
    print(d.name, d.conf, d.box.xyxy)                     # what the detector found
    print(d.classification.name, d.classification.conf)   # what the classifier said
```

Nothing is restated at load time: the letterbox resolution, the crop size, the
thresholds, the softmax and both class maps were written into the file at fusion
time. The same `pipeline.onnx` runs in the browser through the web SDK's
`DetectClassify`. Full guide:
[Fused pipelines](https://mauriciobenjamin700.github.io/ort-vision-sdk/en/guia/pipeline/).

### When finding nothing is an error

`predict()` returns an empty envelope when nothing is detected — the model
looked and found nothing is a successful inference. When an empty result instead
means the surrounding pipeline should stop, opt in:

```python
from ort_vision_sdk import Detector
from ort_vision_sdk.core import NoDetectionsError

det = Detector("yolov8n.onnx", conf_threshold=0.7, raise_on_empty=True)

try:
    result = det.predict("img.jpg")[0]
except NoDetectionsError as error:
    print(error)   # No detections in img.jpg: nothing cleared conf_threshold=0.7.
```

`conf_threshold` is what decides whether something counts as a detection, so
"nothing detected" and "nothing confident enough" are the same case — raise the
threshold and the error covers the stricter bar. Available on `Detector`,
`Segmenter` and `DetectClassify`, and overridable per call
(`predict(img, raise_on_empty=False)`).

### Instance segmentation

```python
from ort_vision_sdk import Segmenter

seg = Segmenter(
    "yolov8n-seg.onnx",
    labels="coco",
    mask_threshold=0.5,              # cutoff for soft → binary mask
)

result = seg.predict("street.jpg")[0]

# Same Boxes view as the detector …
print(result.boxes.xyxy, result.boxes.cls, result.boxes.conf)

# … plus per-instance binary masks
for inst in result:
    print(inst.name, inst.conf, inst.box.xyxy)
    print(inst.mask.shape)           # (h, w) uint8 ∈ {0, 255}, cropped to bbox
    print(inst.segmented_image.shape) # (h, w, 3) RGB with background zeroed out
```

---

## Inputs

Every `predict()` accepts the same set of image inputs:

```python
from pathlib import Path
from PIL import Image
import numpy as np

clf.predict("dog.jpg")               # str path
clf.predict(Path("dog.jpg"))         # pathlib
clf.predict(open("dog.jpg", "rb").read())   # raw bytes (PNG, JPEG, ...)
clf.predict(Image.open("dog.jpg"))   # PIL — any mode, converted to RGB
clf.predict(np.zeros((480, 640, 3), dtype=np.uint8))  # HWC uint8 RGB ndarray
```

Need to load an image once and reuse it? Use the same loader the SDK uses internally:

```python
from ort_vision_sdk import load_image
img = load_image("dog.jpg")          # HWC uint8 RGB
clf.predict(img)
```

---

## Labels

Tasks resolve labels at construction time via `resolve_labels`:

```python
from ort_vision_sdk import Classifier, COCO_CLASSES, resolve_labels

# 1) Built-in preset (currently: "coco")
det = Detector("yolov8n.onnx", labels="coco")

# 2) Explicit list / tuple
clf = Classifier("model.onnx", labels=["cat", "dog", "fox"])

# 3) Sparse dict — gaps filled with "class_<id>"
clf = Classifier("model.onnx", labels={0: "cat", 2: "fox"})

# 4) File path — one class per line
clf = Classifier("model.onnx", labels="imagenet_labels.txt")

# 5) None (default) — reads the `names` the export baked into the model
#    metadata; without them, auto-generates "class_0", "class_1", ...
#    (classification) or uses the COCO preset (detection/segmentation)
clf = Classifier("model.onnx", labels=None)
```

`names` on every result is the canonical `dict[int, str]` mapping (mirrors Ultralytics' `model.names`).

> **The model decides.** Both the input resolution and the class names are read
> from the `.onnx` itself: the graph's declared shape wins over `input_size`
> (ORT would reject anything else), and `labels=None` resolves the `names`
> Ultralytics baked into the export. See
> [O modelo manda / The model decides](https://mauriciobenjamin700.github.io/ort-vision-sdk/guia/modelo/).

---

## Execution providers

By default the SDK picks the first available provider in ORT's preference order. To pin a specific backend, pass `providers=` with either short aliases or canonical ORT names:

```python
det = Detector("yolov8n.onnx", providers=["cuda", "cpu"])
det = Detector("yolov8n.onnx", providers=["tensorrt", "cuda", "cpu"])
det = Detector("yolov8n.onnx", providers=["CUDAExecutionProvider"])  # canonical name
```

Aliases supported: `"cpu"`, `"cuda"`, `"tensorrt"`, `"directml"`, `"coreml"`, `"openvino"`, `"rocm"`. Anything else is forwarded verbatim to ORT.

To pass provider options, use a `(name, options)` pair — the form `onnxruntime.InferenceSession` itself accepts:

```python
det = Detector(
    "yolov8n.onnx",
    providers=[
        ("tensorrt", {"trt_engine_cache_enable": True, "trt_engine_cache_path": "./trt"}),
        ("cuda", {"cudnn_conv_algo_search": "HEURISTIC"}),
        "cpu",
    ],
)
```

### Offline graph optimization

`optimize_model()` runs ONNX Runtime's graph optimizer once, at build time, and marks the output so the web SDK loads it without optimizing again:

```python
from ort_vision_sdk import optimize_model

optimize_model("yolov8n.onnx", "yolov8n.opt.onnx")
```

### INT8 quantization

`quantize_model()` (the `[quantize]` extra) writes a static INT8 copy, calibrated with the same preprocessing `predict()` uses. On a YOLO11n-seg: 11.7 MB → 3.5 MB, and a full Python `predict()` 37.5 ms → 16.8 ms. Validate accuracy on your own data before shipping. It starts from an FP32 export: an FP16 one raises `ValueError`.

```python
from pathlib import Path

from ort_vision_sdk import quantize_model

quantize_model("yolov8n-seg.onnx", "yolov8n-seg.int8.onnx", sorted(Path("calibration/").glob("*.jpg")))
```

### FP16 conversion

`convert_to_fp16()` (the `[mobile]` extra) writes a float16 copy that keeps float32 inputs and outputs, so tasks run it unchanged. A source that is already FP16 raises `ValueError`. Measure latency and validate accuracy on the target device before shipping.

```python
from ort_vision_sdk import convert_to_fp16

convert_to_fp16("yolov8n.onnx", "yolov8n.fp16.onnx")
```

### ORT format for mobile

`export_ort()` (the `[mobile]` extra) converts an `.onnx` model to the `.ort` format that ORT Mobile loads in native Android and iOS apps, and writes the `required_operators` config next to it. `style="fixed"` (default) optimizes at conversion time, which suits the CPU and XNNPACK; `style="runtime"` lets the device optimize after NNAPI or CoreML partitioning. The metadata is preserved, and the runtime on the device must be at least as new as the `onnxruntime` that converted the file; converting with the app's own version (`pip install "onnxruntime==<app version>"`) removes that variable. A `fixed` `.ort` built from an FP16 source comes out with FP32 weights plus casts, about twice the size, so it is not an FP16 variant: compare FP16 on the device through the `.onnx`.

```python
from ort_vision_sdk import export_ort

exported = export_ort("yolov8n.onnx", "mobile/yolov8n.ort")
print(exported.model, exported.operators_config)
```

### Comparing model variants

`benchmark_model()` measures one file through the task that runs it: size, task creation time (`session_ms`, the median of `session_runs` builds after an untimed priming one) and p50/p95 of each `predict()` stage. Images are decoded once up front, so `load` reflects in-memory arrays. A desktop number is a reference, not the answer for a phone: measure on the target device too.

```python
from ort_vision_sdk import benchmark_model

for variant in ("yolov8n.onnx", "yolov8n.fp16.onnx", "mobile/yolov8n.ort"):
    report = benchmark_model(variant, ["sample.jpg"], task="detect", runs=50, warmup=5, session_runs=5)
    print(variant, report.size_bytes, report.session_ms, report.total.p50, report.total.p95)
```

### Warm-up

`task.warmup()` runs the model once on a zero tensor, so the first request does not pay CUDA's arena allocation, cuDNN's algorithm search or TensorRT's engine build.

Guide: [PT-BR](https://mauriciobenjamin700.github.io/ort-vision-sdk/guia/desempenho/) · [EN](https://mauriciobenjamin700.github.io/ort-vision-sdk/en/guia/desempenho/).

For fine-grained control (graph optimization, threading, profiling) pass an `ort.SessionOptions` instance:

```python
import onnxruntime as ort

opts = ort.SessionOptions()
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
opts.intra_op_num_threads = 4

det = Detector("yolov8n.onnx", session_options=opts)
```

---

## Inference backends

The default backend is the in-process ONNX Runtime (`OrtSession`). Everything
else in the SDK — preprocessing, postprocessing, result decoding — is pure NumPy,
so you can swap **just the inference engine** by passing a `backend=` that
satisfies the `InferenceBackend` protocol. This runs the SDK where there is no
`onnxruntime` Python wheel — `onnxruntime-web` in the browser, or the native
`onnxruntime-android` AAR over a bridge — with the pipeline still in Python:

```python
det = Detector("model.onnx", backend=my_backend)  # model_path/providers ignored
```

See the [inference-backends guide](https://mauriciobenjamin700.github.io/ort-vision-sdk/guia/backends/)
for the protocol and a complete example.

---

## Result objects

Each `predict()` call returns `list[Results]` of length 1 (per image), so the typical pattern is `results[0]`. The envelope is **iterable and indexable** — iterating yields per-instance dataclasses, so legacy "list of detections" code works with one extra `[0]`.

| Envelope                | Bulk view        | Iterating yields     | Notable fields                                       |
| ----------------------- | ---------------- | -------------------- | ---------------------------------------------------- |
| `ClassificationResults` | `probs`          | n/a (single result)  | `cls`, `conf`, `name`, `probabilities`               |
| `DetectionResults`      | `boxes`          | `DetectionResult`    | `cls`, `conf`, `box.xyxy`, `cropped_image`           |
| `SegmentationResults`   | `boxes`, `masks` | `SegmentationResult` | `cls`, `conf`, `box.xyxy`, `mask`, `segmented_image` |

Every envelope also exposes `names`, `orig_img`, `orig_shape`, `path`, and `speed` — a per-stage timing breakdown filled in by every `predict()`:

```python
results = detector.predict("street.jpg")
print(results[0].speed)
# {"load": 84.2, "preprocess": 11.7, "inference": 118.9, "postprocess": 6.4}
```

Milliseconds. `preprocess` / `inference` / `postprocess` measure the same boundaries Ultralytics reports; `load` is the read/decode this SDK does inside `predict()`, which on a cold page cache dominates everything else. Loading the model is *not* included — that is startup cost. `SpeedTimer` (from `ort_vision_sdk.core`) times your own pipeline stages with the same boundaries.

The bulk views (`Boxes`, `Probs`, `Masks`) match Ultralytics one-to-one: `boxes.xyxy`, `boxes.xywh`, `boxes.xyxyn`, `boxes.xywhn`, `boxes.cls`, `boxes.conf`, `boxes.data`; `probs.top1`, `probs.top5`, `probs.top1conf`, `probs.top5conf`, `probs.data`; `masks.data`, `masks.xyxy`.

Per-instance dataclasses (`DetectionResult`, `SegmentationResult`, `ClassProbability`, `ClassificationResult`) carry the verbose names (`class_id`, `class_name`, `confidence`, `bbox`) as canonical fields and expose Ultralytics aliases (`cls`, `name`, `conf`, `box`) as read-only properties — pick whichever style your codebase already uses.

---

## Async inference

Each task class exposes two async variants of `predict()` that match the sync signature exactly. Pick the one that matches your concurrency profile:

| Method | Mechanism | Use when |
| --- | --- | --- |
| `predict()` | Synchronous | Scripts, notebooks, batch pipelines without an event loop |
| `async_predict()` | `asyncio.to_thread` | Default async path — FastAPI/AnyIO/Quart handlers and other async code. Off-loads the whole pipeline (preprocess + run + postprocess) to the asyncio default executor's thread pool, freeing the event loop. One Python thread per in-flight inference. |
| `ort_async_predict()` | `InferenceSession.run_async` | High-throughput concurrency — many simultaneous awaits should share a single thread pool. Pre-/post-processing run on the event loop thread; the model run is dispatched to the ONNX Runtime internal pool you configured via `SessionOptions.intra_op_num_threads` / `inter_op_num_threads`. Requires `onnxruntime>=1.16`. |

The same split is available on the underlying session — `OrtSession.async_run` / `OrtSession.ort_async_run` — for callers building their own pipelines.

### FastAPI handler (default async)

```python
from fastapi import FastAPI, UploadFile
from ort_vision_sdk import Detector

app = FastAPI()
det = Detector("yolov8n.onnx")

@app.post("/detect")
async def detect(file: UploadFile) -> dict[str, list[dict[str, float | int | str]]]:
    image_bytes = await file.read()
    result = (await det.async_predict(image_bytes))[0]
    return {
        "detections": [
            {"name": d.name, "conf": d.conf, "x1": d.box.x1, "y1": d.box.y1,
             "x2": d.box.x2, "y2": d.box.y2}
            for d in result
        ]
    }
```

### High-concurrency batch (ORT pool)

```python
import asyncio
import onnxruntime as ort
from ort_vision_sdk import Detector

# Configure the ORT thread pool — all in-flight inferences share these threads.
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
opts.inter_op_num_threads = 1

det = Detector("yolov8n.onnx", session_options=opts)

async def detect_all(paths: list[str]) -> list[list]:
    # Hundreds of concurrent awaits, all sharing the ORT pool of 4 threads —
    # no Python thread spawned per await.
    return await asyncio.gather(*(det.ort_async_predict(p) for p in paths))

results = asyncio.run(detect_all([f"img_{i}.jpg" for i in range(200)]))
```

### Rule of thumb

- **One-off async call inside a request handler** → `async_predict`
- **Hundreds of concurrent inferences** (queue worker, batch endpoint) → `ort_async_predict`

## Common patterns

### Iterate detections only

```python
for d in det.predict("img.jpg")[0]:
    print(d.name, d.conf, d.box.xyxy)
```

### Filter by class

```python
result = det.predict("img.jpg")[0]
people = [d for d in result if d.name == "person"]
```

### Save crops

```python
from PIL import Image
for i, d in enumerate(det.predict("img.jpg")[0]):
    Image.fromarray(d.cropped_image).save(f"crop_{i}.png")
```

### Batch over a folder

```python
from pathlib import Path
for path in Path("images").glob("*.jpg"):
    result = det.predict(path)[0]
    print(path.name, len(result), "detections")
```

### Override per-call thresholds (detector)

```python
result = det.predict("img.jpg", conf_threshold=0.4, iou_threshold=0.5)[0]
```

---

## Status

This project is **alpha** — the public API is stable enough to build against, but minor versions may introduce breaking changes during the pre-1.0 phase. Pin the version range you build against.

- Source code & issues: <https://github.com/mauriciobenjamin700/ort-vision-sdk>
- Changelog: <https://github.com/mauriciobenjamin700/ort-vision-sdk/blob/main/sdk-python/CHANGELOG.md>
- Browser counterpart (TypeScript): [`@mauriciobenjamin700/ort-vision-sdk-web`](https://www.npmjs.com/package/@mauriciobenjamin700/ort-vision-sdk-web)

## License

MIT — see [LICENSE](https://github.com/mauriciobenjamin700/ort-vision-sdk/blob/main/sdk-python/LICENSE).
