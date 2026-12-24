# Reference — Python API

Public surface of the `ort-vision-sdk` package (everything is importable
directly from `ort_vision_sdk`).

## Tasks

| Class | Description |
| --- | --- |
| `Classifier` | Image classification (output `(1, num_classes)`). |
| `Detector` | Object detection (anchor-free YOLO heads). |
| `Segmenter` | Instance segmentation (YOLO-seg heads). |
| `DetectClassify` | Fused detector → classifier pipeline, in a single `.onnx`. |
| `VisionTask` | Common base class (do not instantiate directly). |
| `DetectorHead` | Type of the detection decoder families (e.g. `"yolo"`). |
| `SegmenterHead` | Type of the segmentation decoder families (e.g. `"yolo-seg"`). |

Each task exposes three inference variants with the **same signature**:
`predict()`, `async_predict()` (`asyncio.to_thread`) and `ort_async_predict()`
(`InferenceSession.run_async`). All return `list[Results]` of length 1 per image.

### Constructors (summary)

```python
Classifier(model_path, *, labels=None, providers=None, session_options=None,
           backend=None, input_size=None, mean=..., std=..., apply_softmax=True)

Detector(model_path, *, head="yolo", labels=None, providers=None,
         session_options=None, backend=None, input_size=None,
         conf_threshold=0.25, iou_threshold=0.45, max_detections=300,
         raise_on_empty=False)

Segmenter(model_path, *, head="yolo-seg", labels=None, providers=None,
          session_options=None, backend=None, input_size=None,
          conf_threshold=0.25, iou_threshold=0.45, max_detections=300,
          mask_threshold=0.5, raise_on_empty=False)

DetectClassify(model_path, *, labels=None, classifier_labels=None,
               raise_on_empty=False, providers=None, session_options=None,
               backend=None)
```

`DetectClassify` takes only these parameters because everything else — the
resolution, the crop size, the thresholds, the softmax, the class names of both
stages — was written into the file at fusion time. See
[Fused pipelines](../guia/pipeline.md).

All three constructors accept `backend=` (v0.4.0): inject an `InferenceBackend`
to run inference outside the in-process ONNX Runtime (browser, Android). When
given, `model_path`/`providers`/`session_options` are ignored. See the
[backends guide](../guia/backends.en.md).

`input_size=None` and `labels=None` (v0.6.0) mean "ask the model": the
resolution comes from the shape the graph declares and the names come from the
`names` metadata, with the previous defaults (224/640, COCO preset) as
fallbacks. See [The model decides](../guia/modelo.en.md).

`Detector.predict()` and `Segmenter.predict()` accept per-call overrides:
`conf_threshold`, `iou_threshold`, `classes`.

## Inference backends

| Symbol | Description |
| --- | --- |
| `InferenceBackend` | Inference-engine protocol — metadata (`input_name`/`input_shape`/`output_names`/`output_shapes`) + `run`/`async_run`/`ort_async_run`. |
| `MetadataBackend` | Capability protocol: backends that can read the model's metadata map. Separate because a native bridge may not be able to. |
| `read_metadata(backend)` | Reads a backend's metadata map, returning `{}` when it does not offer the capability. |
| `OrtSession` | Default backend (in-process ONNX Runtime); satisfies both protocols. |
| `OrtSession.metadata` | The model's custom metadata map (`names`, `task`, `imgsz`, ...). |
| `OrtSession.input_shape` | Declared shape of the first input (dynamic axes as strings). |
| `OrtSession.providers` | Providers ORT **registered** — the answer to "where is this running". |
| `OrtSession.requested_providers` | Providers that were **asked for**, after alias expansion and auto-selection. |
| `Normalization` / `resolve_normalization(...)` / `is_ultralytics_classifier(...)` | Which preprocessing the classifier expects, read from the model metadata. |
| `Classifier.normalization` | Name of the normalization in effect (`imagenet`, `ultralytics`, `none`, `custom`). |

## Result envelopes

| Envelope | Bulk view | Iterating yields | Notable fields |
| --- | --- | --- | --- |
| `ClassificationResults` | `probs` | n/a (single result) | `cls`, `conf`, `name`, `probabilities` |
| `DetectionResults` | `boxes` | `DetectionResult` | `cls`, `conf`, `box.xyxy`, `cropped_image` |
| `DetectClassifyResults` | `boxes` | `DetectionResult` | + `classification`, plus `classifier_names` on the envelope |
| `SegmentationResults` | `boxes`, `masks` | `SegmentationResult` | `cls`, `conf`, `box.xyxy`, `mask`, `segmented_image` |

Every envelope also exposes `names`, `orig_img`, `orig_shape`, `path`, and
`speed` — a `dict[str, float]` holding `load`, `preprocess`, `inference` and
`postprocess` in milliseconds, filled in by every `predict()`. See
[Inference cost](../guia/velocidade.md).

## Bulk views (Ultralytics-style)

| Class | Attributes |
| --- | --- |
| `Boxes` | `xyxy`, `xywh`, `xyxyn`, `xywhn`, `cls`, `conf`, `data` |
| `Probs` | `top1`, `top5`, `top1conf`, `top5conf`, `data` |
| `Masks` | `data`, `xyxy` |

## Per-instance types

| Type | Canonical fields | Ultralytics aliases |
| --- | --- | --- |
| `DetectionResult` | `class_id`, `class_name`, `confidence`, `bbox`, `cropped_image`, `classification` | `cls`, `name`, `conf`, `box` |
| `SegmentationResult` | + `mask`, `segmented_image` | `cls`, `name`, `conf`, `box` |
| `ClassificationResult` | `class_id`, `class_name`, `confidence` | `cls`, `name`, `conf` |
| `ClassProbability` | `class_id`, `class_name`, `probability` | `cls`, `name` |
| `BoundingBox` | `x1`, `y1`, `x2`, `y2` + `xyxy` | — |

## Errors

Exported exception hierarchy: `OrtVisionError` (base), `ImageLoadError`,
`InferenceError`, `LabelMapError`, `ModelLoadError`,
`ProviderNotAvailableError`, `FusionError`, `NoDetectionsError`.

| Exception | When |
| --- | --- |
| `ModelLoadError` | The model does not load, or the requested `head` does not exist. |
| `InferenceError` | The run fails, or the model output is missing, empty or has an unexpected shape (tasks and decoders). |
| `ImageLoadError` | The image does not decode, or a preprocessing helper gets an array that is not 3-channel HWC. |
| `LabelMapError` | The labels do not resolve. |
| `ProviderNotAvailableError` | The requested provider does not exist in this ONNX Runtime build. |
| `FusionError` | Two models cannot be fused, or the file is not a fused pipeline. |
| `NoDetectionsError` | Nothing was detected and `raise_on_empty` is on. |

The first three are also `ValueError`s when the failure is the `head`, the shape of
the output or an invalid array, so code that already caught `ValueError` keeps
working. `normalization` next to `mean`/`std` stays a plain `ValueError`: it is a
programming error.

They all come from the package root, the same way the web SDK exports them:

```python
from ort_vision_sdk import Detector, ModelLoadError, OrtVisionError

try:
    det = Detector("yolov8n.onnx", labels="coco")
except ModelLoadError as exc:
    print("the model did not load:", exc)
except OrtVisionError as exc:
    print("any other SDK failure:", exc)
```

## Empty results

`Detector`, `Segmenter` and `DetectClassify` take `raise_on_empty` on the
constructor and as a per-call override on `predict()`. Default `False`: finding
nothing returns an empty envelope, not an error. With `True`, it raises
`NoDetectionsError` — see
[When finding nothing is an error](../guia/deteccao.md#when-finding-nothing-is-an-error).

| Symbol | Description |
| --- | --- |
| `raise_on_empty` | Constructor and `predict()` argument; the per-call value wins. |
| `NoDetectionsError` | Raised when nothing survives and the flag is in effect. |
| `require_detections(count, ...)` | The helper the three tasks share, exported for anyone building their own task. |

## Composing pipelines (`[compose]` extra)

| Symbol | Description |
| --- | --- |
| `compose.fuse_detect_classify(...)` | Fuses a YOLO detector and a classifier into one `.onnx`, and validates the result by running it. |
| `compose.build_bridge(...)` | Builds just the bridge subgraph (NMS → RoiAlign → normalization). Useful for inspection. |
| `compose.MIN_OPSET` | Lowest opset the bridge requires (16, because of `RoiAlign`). |
| `compose.Normalization` | `"auto"`, `"imagenet"`, `"ultralytics"` or `"none"` — which preprocessing the classifier expects. |
| `FusionError` | Raised when two models cannot be fused, or a loaded file is not a pipeline. |

This module is the only one that imports `onnx`, and it ships only with
`pip install "ort-vision-sdk[compose]"`. Running the fused model does not need
it. See [Fused pipelines](../guia/pipeline.md).

## Offline graph optimization

| Symbol | Description |
| --- | --- |
| `optimize_model(model, output, level="extended")` | Writes a copy of the model with its graph already optimized by ORT and marked in its metadata. The web SDK loads a marked file without optimizing it again. See [Optimizing creation and inference](../guia/desempenho.md). |
| `GRAPH_OPTIMIZATION_KEY` | The mark's metadata key (`"ort_vision_sdk.graph_optimization"`). |
| `quantize_model(model, output, calibration, task=None, per_channel=True)` | Writes an INT8 (QDQ) copy of the model, calibrated with the task's own preprocessing. Refuses an FP16 source. `[quantize]` extra. |
| `QUANTIZATION_KEY` | Metadata key `quantize_model` writes (`"ort_vision_sdk.quantization"`); the web SDK runs a marked model on WASM. |
| `convert_to_fp16(model, output)` | Writes an FP16 copy of the model, keeping float32 inputs and outputs and the metadata. Refuses a source that is already FP16. `[mobile]` extra. |
| `export_ort(model, output, *, style="fixed")` | Converts an `.onnx` to the ORT Mobile `.ort` format and writes the `required_operators` config next to it, preserving the metadata. `"fixed"` optimizes at conversion; `"runtime"` lets the device optimize after NNAPI/CoreML partitioning. `[mobile]` extra. |
| `OrtExport` | What `export_ort` returns: `model` (the `.ort`) and `operators_config`. |
| `OrtOptimizationStyle` | `Literal["fixed", "runtime"]`. |
| `benchmark_model(model, images, *, task=None, runs=50, warmup=5, session_runs=5, providers=None)` | Measures one model variant through its own task: file size, task creation time (`session_ms`: median of `session_runs` builds, after an untimed priming one) and p50/p95 of each `predict()` stage. Images are decoded once before measuring, so `load` reflects in-memory arrays. No extra needed. |
| `BenchmarkReport` | What `benchmark_model` returns: `model`, `size_bytes`, `session_ms`, `stages`, `total`, `runs`, `providers` and `ort_version`. |
| `StageStats` | `p50` and `p95` percentiles, in milliseconds. |

## Images and labels

| Symbol | Description |
| --- | --- |
| `load_image(image)` | Loads any supported input into an HWC uint8 RGB `ndarray`. |
| `ImageInput` | Union type of the inputs accepted by `predict()`. |
| `ImageArray` | Alias for the HWC uint8 RGB `ndarray`. |
| `resolve_labels(spec, ...)` | Resolves a `LabelSpec` into `dict[int, str]`. |
| `LabelSpec` | Union type accepted by `labels=` (preset, list, dict, path, None). |
| `COCO_CLASSES` | Tuple with the 80 classes of the COCO preset. |

## What the model declares

| Symbol | Description |
| --- | --- |
| `spatial_input_size(shape)` | Pulls `(width, height)` out of a static NCHW shape; `None` when the axes are dynamic. |
| `resolve_input_size(...)` | Applies the graph → caller → fallback precedence, warning when the caller contradicts a static graph. |
| `model_names(metadata)` | Parses Ultralytics' `names` (the `repr` of a `dict[int, str]`) with `ast.literal_eval`; `None` when absent or unusable. |
| `parse_names(raw)` | The same parser over any string — used for both class maps of a fused pipeline. |
| `FusionSpec` | What a fused pipeline declares about itself; `FusionSpec.from_metadata(...)` reads it back. |
| `CropSource` | `"detector_input"` or `"original"` — where the bridge crops the boxes from. |
| `task.input_size` | The resolution the task actually preprocesses to. |

## Providers and timing

| Symbol | Description |
| --- | --- |
| `available_providers()` | Providers this ONNX Runtime build registered. |
| `resolve_providers(requested)` | Normalizes aliases (`"cuda"`, `"gpu"`) to ORT names and applies the preference order. `(name, options)` pairs keep their options intact. |
| `ProviderSpec` | One provider: its name, or a `(name, options)` pair as `InferenceSession` accepts it (TensorRT cache, `cudnn_conv_algo_search`...). |
| `OrtSession.providers` | Providers ORT **actually** registered for the session. |
| `OrtSession.requested_providers` | What was asked for, after defaults. A request ORT drops raises a `UserWarning`. |
| `task.warmup(runs=1)` | Runs the model on a zero tensor, in the declared dtype, to pay the first inference (CUDA arena, cuDNN, TensorRT engine) before the first request. |
| `SpeedTimer` / `STAGES` / `Stage` | The per-stage timer that fills each `Results.speed`, the stage names, and their type. |

## Fused pipelines — graph names

| Symbol | Description |
| --- | --- |
| `FusionSpec.from_metadata(metadata)` | Reads what a fused pipeline declares about itself; `None` when the model is not a pipeline. |
| `INPUT_IMAGE` / `INPUT_SOURCE` / `INPUT_SCALE` / `INPUT_PAD` | Input names of the fused graph. |
| `OUTPUT_BOXES` / `OUTPUT_SCORES` / `OUTPUT_CLASSES` / `OUTPUT_NUM_DETECTIONS` / `OUTPUT_PROBS` | Output names. |
| `METADATA_PREFIX` / `FUSION_KIND_DETECT_CLASSIFY` | The `ovs.` namespace and the pipeline family. |

## Pre/postprocessing utilities

For anyone building their own pipeline, the root exports the primitives the
tasks use: `letterbox`, `resize`, `normalize`, `to_chw`, `to_tensor`,
`add_batch_dim`, `reduction_factor`, `from_cv2`/`to_cv2`, `softmax`, `topk`,
`nms`, `batched_nms`, `decode_yolo`, `decode_yolo_anchors` and
`decode_yolo_seg`.

`nms` and `batched_nms` take a keyword-only `max_detections=`: they stop once that
many boxes are kept and return exactly the start of the unlimited answer. The
decoders already pass their own `max_detections`.

The normalization constants come with them: `IMAGENET_MEAN`, `IMAGENET_STD`,
`IDENTITY_MEAN`, `IDENTITY_STD`, `CUSTOM_NORMALIZATION`, and the
`NORMALIZATION_PRESETS` table.

!!! note "Source of truth"
    The full signatures, with types and docstrings, live in the source at
    [`sdk-python/src/ort_vision_sdk/`](https://github.com/mauriciobenjamin700/ort-vision-sdk/tree/main/sdk-python/src/ort_vision_sdk).
    This page summarizes the public surface exported in `__init__.py`.
