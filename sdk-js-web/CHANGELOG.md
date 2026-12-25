# Changelog

All notable changes to `@mauriciobenjamin700/ort-vision-sdk-web` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.15.0] - 2026-12-25

### Added

- **`nms` and `batchedNms` take `{ maxDetections }`.** They stop once that many
  boxes are kept and return exactly the first `maxDetections` entries of the
  unlimited answer. Without it nothing changes.

### Changed

- **NMS of a one-class detector is several times faster, with the same output.**
  With a single class every candidate lands in one group, and the pass compared
  each kept box with every candidate left. Kept boxes are now filed in a grid, so
  a candidate only meets the ones near it, and the decoders stop at
  `maxDetections` instead of finishing and cutting. Medians from
  `node scripts/bench_web.mjs --reps 100 --warmup 30` against the 0.14.0 code on
  the same machine (Node 24.15.0): `nms` over 2000 spread boxes 7.97 → 1.24 ms,
  one-class decode of 2000 spread candidates 12.77 → 0.41 ms, of 2000 candidates
  on 40 objects 1.39 → 0.50 ms. `test/nms.equivalence.test.ts` checks the indices
  against the previous implementation.

### Fixed

- **`error.name` survives minification.** `OrtVisionError` read it from
  `new.target.name`, and a minifier renames classes, so a production bundle
  reported a stray letter instead of `"ModelLoadError"`. Every class now carries
  its name as a literal. A subclass of your own inherits the parent's `name`
  unless it sets one.
- **Task, decoder and preprocessing failures are `OrtVisionError`s.** They threw
  a generic `Error`, so `instanceof OrtVisionError` missed them. An unsupported
  `head` is now a `ModelLoadError`; a missing, empty or misshapen model output an
  `InferenceError`; an invalid resize/letterbox target or a buffer of the wrong
  length (`resize`, `toCHW`, `fromCv2`) an `ImageLoadError`. Messages are
  unchanged and they are all still `instanceof Error`. A contradictory
  `normalization` / `mean` / `std` stays a `RangeError`: that is a programming
  error, not a vision failure.

## [0.14.0] - 2026-12-05

### Changed

- **`onnxruntime-web` is loaded on demand, no longer imported statically.** A
  static import put ONNX Runtime's JavaScript into every chunk that reached the
  package, so an app importing a task from its boot path — or through a barrel
  that re-exports one — paid for the runtime before its first paint, even on a
  screen that never runs a model. On a production PWA the runtime chunk was
  101.6 kB brotli of the 283.6 kB its `index.html` loaded. Measured with a
  one-line app (`import { Classifier }`, esbuild `--bundle --splitting
  --minify`, brotli): initial chunk 98.2 kB → 8.8 kB, with ONNX Runtime (90.2 kB)
  in a chunk fetched on the first `OrtSession.create`. Nothing changes for code
  that goes through the tasks or `OrtSession`.

### Added

- **`loadOrtRuntime()` and the `OrtRuntime` type.** Loads `onnxruntime-web` once
  and returns its namespace; a failed import is retried on the next call. Call
  it early to start the download ahead of the first session, or before
  `toFloat32Tensor` when no session exists yet — that helper is synchronous and
  now throws `OrtVisionError` when the runtime has not been loaded. Web-only:
  the Python SDK imports `onnxruntime` at module load and has no bundle to keep
  it out of.

## [0.13.0] - 2026-11-20

### Added

- **A session on WebGPU falls back once when a run fails there.** Kernels are
  checked against the graph on the first run, not at creation, so a model
  WebGPU cannot run still built on it and then failed every `predict()` — the
  FAMACHApp detector (Ultralytics 8.4.14, opset 12, float16) fails with
  `[WebGPU] Kernel "[Resize] /model.11/Resize" failed. Error: Invalid data
  type` on an Android Mali GPU, and asking for `["webgpu", "wasm"]` meant no
  inference at all there. Now a run that fails inside the WebGPU backend (its
  errors start with `[WebGPU]`) rebuilds the session on the remaining
  providers (WASM when none was given), retries the same run, drops `webgpu`
  from `session.providers` and warns once. Any other error is raised as
  before. A URL model is fetched again for the rebuild rather than kept in
  memory; `session.raw` is a different object afterwards.

### Changed

- **The letterbox and resize pipelines keep their target canvas on the GPU**
  (`willReadFrequently: false`, was `true`). The attribute moves the backing
  store to software, so the downscale from a full-resolution, GPU-backed
  source ran on the CPU. Draw plus `getImageData`, measured on the browser
  bench over four runs on an Android phone (Mali Bifrost, 320×320): 4–6 ms
  saved in every run while inference ran on WebGPU, within noise (−4.2 to
  +2.7 ms) while it ran on WASM; 3.0 → 2.4 ms on a desktop RTX. The pixels
  handed to the model are unchanged (0 difference on the phone). Chrome may
  log a `willReadFrequently` hint for this canvas; on this path the
  measurement says otherwise.
### Fixed

- **A float16 model no longer returns all zeros on WebGPU without
  `shader-f16`.** On such an adapter `onnxruntime-web` builds the session, and
  every run succeeds with an all-zero output — no boxes, no scores, no error.
  Measured on 1.25.1 (SwiftShader) with a half-precision YOLO11n detector whose
  inputs and outputs are float32, so the declared input types never gave it
  away: 0 detections, against 1 at confidence 0.9458 on WASM. `OrtSession.create`
  now reads the model's weights (initializers and `Constant` tensors) and, when
  any is float16 and the adapter lacks `shader-f16`, drops `webgpu` with a
  console warning, falling back to WASM when nothing else is left. Float32
  models and adapters that offer `shader-f16` are untouched. Only models whose
  bytes the SDK holds are checked: a URL loaded with `readMetadata: false` and
  no cache is passed to ORT unread.

## [0.12.0] - 2026-10-03

### Changed

- **`onnxruntime-web` peer floor: `>=1.17.0` → `>=1.22.0`.** Below 1.22 the
  runtime reports no input or output shapes for a session
  (`inputMetadata` / `outputMetadata` are `undefined`; measured on 1.17.3,
  1.18.0, 1.19.2, 1.20.1 and 1.21.0). 1.22 is now the lowest version the test
  suite runs against a real runtime, on every PR. See *Migration* below.

- **`engines.node`: `>=18` → `>=20`.** Node 18 has been out of support since
  April 2025. CI now runs Node 20, 22 and 24; 24 is the only one with
  `Float16Array`, so the half-precision path finally runs unstubbed in CI.

### Fixed

- **Input size and class count no longer fall back to defaults on
  `onnxruntime-web` < 1.22.** The tasks read both off the shapes the session
  declares, and those runtimes declared none: a 64x64 detector was fed
  640x640 and ORT aborted with `Got invalid dimensions for input`, a 32x32
  classifier got 224x224, and a model without baked-in names was labelled with
  the 80 COCO classes. `OrtSession` now reads the shapes from the `.onnx`
  itself when the runtime reports none — the same bytes it already walks for
  the metadata and the input types, keyed by value name so an initializer
  listed among the graph inputs does not shift them. A URL model loaded with
  `readMetadata: false` still has no bytes to read and declares nothing.

### Internal

- **End-to-end tests against a real `onnxruntime-web`** (`test/e2e/`). Every
  other web test mocks the runtime, which is how three defects shipped: FP16
  feeds (#50), the 1 MB graph read (#54) and mask coefficients counted as
  segmentation classes (0.11.0). The new suite runs the tasks on the same tiny
  `.onnx` fixtures as `sdk-python/tests/test_e2e_onnx.py` and asserts the same
  hard-coded numbers; reintroducing the 0.11.0 segmenter bug fails it with
  `Resolved 3 labels but the model has 35 classes.` A new CI job runs it on
  `onnxruntime-web` 1.22.0 and on the latest release. Node gets a canvas from
  `@napi-rs/canvas`, a dev dependency only.

### Migration

```bash
npm install onnxruntime-web@latest   # any version >= 1.22.0
```

Serve the `.wasm` files of the same version. Nothing changes for code already
on `onnxruntime-web` >= 1.22 and Node 20+.

## [0.11.0] - 2026-10-03

### Added

- **`cache` option on every task's `create`.** `cache: true` (or a bucket name)
  keeps a URL model in the browser's Cache Storage, so a returning visitor's
  `create` reads the bytes from disk instead of the network. The URL is the key
  and nothing expires it; version the URL when the model changes. Silently
  skipped where Cache Storage is unavailable. `DEFAULT_MODEL_CACHE` names the
  default bucket.

- **Pre-optimized models load without re-optimizing.** A model whose metadata
  carries `GRAPH_OPTIMIZATION_KEY` — written by the Python SDK's new
  `optimize_model` — is created with `graphOptimizationLevel: "disabled"`. On a
  YOLO11n-seg under WASM, session creation went from 29 ms to 12 ms with
  unchanged inference time. An explicit `graphOptimizationLevel` still wins.

- **Provider config objects.** `providers` accepts ORT's config object for a
  provider alongside its name — `{ name: "webgpu", preferredLayout: "NHWC" }` —
  and passes its options through. `session.providers` and
  `requestedProviders` keep reporting names. New `ProviderSpec` type.

- **`HTMLVideoElement` and `VideoFrame` inputs.** A camera loop can hand the
  video straight to `predict()`; the frame on screen at call time is decoded.
  A video without a current frame throws `ImageLoadError`.

- **`QUANTIZATION_KEY`.** A model the Python SDK's `quantize_model` marked runs
  on WASM even when `webgpu` is requested, with a console warning: ORT-Web's
  WebGPU `DequantizeLinear` rejects its quantized bias (`scale and zero-point
  inputs must have the same rank`). On WASM a YOLO11n-seg INT8 model runs at
  52.7 ms vs 68.4 ms for FP32.

- **`RGBImage.deferred(width, height, materialize)`**, an image whose pixels
  are built on the first read of `data`. `RGBImage.data` is now a getter.

### Changed

- **The ORT runtime starts while the model downloads.** The first `create` of
  a URL model creates and releases a session on an embedded 84-byte model, once
  per page and provider list, concurrently with the download, instead of ORT
  fetching and compiling its `.wasm` only after it. First creation with
  bandwidth capped at 5 MB/s: 5020–5145 ms → 2648–2656 ms.

- **Camera frames skip the read-back.** For sources that cannot be translucent
  — a `MediaStream` video, an alpha-less `VideoFrame`, a JPEG blob or URL — the
  decoder hands preprocessing a GPU-side copy and defers the full-resolution
  `getImageData` until `origImg` / crops are read. `load` on a 1080p live video:
  8.5–10.7 ms → 2.0–2.5 ms.

- **Faster mask resize.** `decodeYoloSeg`'s bilinear resize runs separably,
  6.7 → 4.9 ms on the 30-instance benchmark, output unchanged.

- **A pre-optimized model headed for WebGPU logs a warning**: on a
  YOLO11n-seg, ORT placed 2 of its fused nodes on the CPU (none for the
  original export).

- **Faster preprocessing for drawable inputs.** The letterbox and resize
  pipelines draw from the canvas the input was decoded onto instead of
  rebuilding RGBA from the RGB copy and `putImageData`-ing it — two
  full-resolution passes per frame. Measured on a 1080p frame, `preprocess`
  went from ~10 ms to ~5 ms. Inputs with any translucent pixel keep the old
  path, since compositing their alpha would change the colours. The pipelines'
  `run()` takes the canvas as an optional second argument.

- **`croppedImage` / `segmentedImage` are built on first read** when the SDK
  owns the decoded pixels. An `RGBImage` passed by the caller is still cropped
  up front, since its buffer may be refilled by a video loop.

- **Faster postprocessing, bit-identical output.** Measured with the new
  `scripts/bench_web.mjs`: `decodeYolo` 25–54% faster (class-major candidate
  scan), `nms` 37–40% and `batchedNms` 28% faster (score-ordered contiguous
  boxes), `decodeYoloSeg` 61% faster (coefficient-major mask assembly, fused
  resize-and-threshold). Old and new outputs were compared on 1200 randomized
  cases and 50 real-browser runs, with no difference.

- **RGBA ⇄ RGB conversions move one 32-bit word per pixel** on little-endian
  platforms (all browser engines), 20–29% faster at 1080p, with a byte-wise
  fallback.

- **`detectProviders` only requests a WebGPU adapter when `webgpu` was asked
  for**, and runs concurrently with the model download. WASM-only sessions no
  longer pay a `requestAdapter()` round trip, nor log "No available adapters"
  on machines without a GPU.

### Fixed

- **Overlapping `predict()` calls on one task failed** with `Session already
  started`: ORT-Web refuses a second `run` while one is in flight.
  `OrtSession.run` now queues runs per session, so they overlap where they can
  — with `env.wasm.proxy`, two in flight took a 1080p frame from 82–86 ms to
  70–73 ms — and a failed run no longer blocks the ones behind it.

- **`LetterboxPipeline` / `ResizePipeline` `release(result?)`** only frees the
  shared buffer when `result` is the claim that holds it. Releasing a fresh
  allocation used to free the shared buffer while another call still had its
  frame in it — reachable once calls could overlap. The tasks also release in
  a `finally`, so a failed run no longer leaves the buffer claimed.

- **`Segmenter.create` counted mask coefficients as classes.** It read the
  class count with the detection formula, so on `onnxruntime-web` ≥ 1.21 (which
  reports output shapes) a one-class YOLO11n-seg was read as 33 classes and a
  COCO one as 112, and the model's own baked-in names were then rejected with
  `LabelMapError`. The count now subtracts the coefficient axis of the
  prototype output.

## [0.10.0] - 2026-09-13

### Added

- **`detect_segment_classify` pipelines load and run.** `readFusionSpec`
  previously refused the kind outright, so a three-stage `.onnx` fused on the
  Python side could not be opened in the browser at all. The spec now reports
  `hasMasks`, `maskThreshold`, `maskApplied` and `segmenterNames`, and
  `DetectClassify` reads the graph's `masks` output when the model carries one.

- **`DetectionResult.mask`.** Filled with a `Mask` shaped to the box — the same
  contract `Segmenter` produces — and `null` for a two-stage pipeline. The
  crop-space → box-space resampling is nearest-neighbour, matching
  `_mask_to_box` in the Python SDK so both describe an instance identically.

- **`FUSION_KIND_DETECT_SEGMENT_CLASSIFY` and `OUTPUT_MASKS`** are exported from
  the package root, paired with the Python SDK's own.

### Fixed

- **`readFusionSpec` reported `kind: "detect_classify"` whatever the file
  said.** The field was written as a constant rather than from the metadata it
  had just read. Harmless while one kind existed; wrong the moment a second one
  did.


## [0.9.1] - 2026-09-13

### Fixed

- **`readModelInputTypes` gave up on every model anyone would actually load
  (#54).** Descending into the `ModelProto`'s `graph` went through the same
  helper that reads a metadata *string*, which caps a field at 1 MB as a guard
  against a corrupt length. A real export's graph is the file: 21.79 MB, 10.92
  MB and 5.35 MB on the three models this was reported against. The reader
  returned `{}`, the session fell back to "assume float32", and 0.9.0's fix was
  undone for exactly the models it was written for.

  The ceiling now applies to leaf fields being read *out* of the file, not to
  the messages walked *through* to reach them; the graph descent is bounded by
  the buffer length instead.

  The suite could not see this: its fixtures run from 856 B to 14.8 kB, all of
  them comfortably under the cap. Two regression tests build a `ModelProto` with
  a 2 MB graph by hand — cheaper than committing a multi-megabyte `.onnx` — and
  one of them declares float32, because the old code was equally broken there
  and merely guessed right by accident.

### Added

- **A warning when the model's bytes yield no input type at all.** Every ONNX
  graph declares at least one input, so an empty read from bytes means the
  reader failed rather than that the model said nothing. Falling back silently
  is what let #54 ship and reach a consumer: float32 is right for most models
  and wrong for precisely the half-precision ones this reader exists to serve,
  so nothing looks broken until `predict()` throws `Unexpected input data type`.


## [0.9.0] - 2026-09-13

### Fixed

- **A model exported with `half=True` now runs (#50).** Every task built its
  feed as `Float32Array` and nothing read the element type the graph declares,
  so a half-precision export loaded fine and threw on the first `predict()`:
  `Unexpected input data type. Actual: (tensor(float)) , expected:
  (tensor(float16))`. FP16 halves the artifact — 5.11 MB against 10.11 MB on a
  detector, 10.41 against 20.78 on a classifier — which in a browser is the
  difference between the page opening and not.

  The declared type now comes out of the model file itself, in the same pass
  the SDK already makes for `names`: `session.inputMetadata` is `undefined` on
  `onnxruntime-web` 1.20.1, so the session cannot answer this. `OrtSession`
  exposes it as `inputDtype`/`inputDtypes`, and `run()` converts any float32
  feed whose input declares `float16` — one boundary, rather than the fourteen
  `toFloat32Tensor` call sites the tasks are built from. Preprocessing stays in
  `Float32Array` on purpose: `(value / 255 - mean) / std` in half precision
  loses exactly the small differences normalization exists to preserve.

  Outputs are widened back before decoding. Float16 resolves to 0.5 px around
  coordinate 640 and 1.0 px around 1280, so decoding boxes in that type would
  quantise every coordinate before NMS and the scale-back to original-image
  pixels ever ran.

- **A browser without `Float16Array` is refused at `create()`, not at the first
  frame.** ORT requires a real `Float16Array` for a half tensor — the same bits
  in a `Uint16Array` are rejected — and not every browser has one. Loading a
  half-precision model there now fails immediately with a message naming the
  inputs and the missing global, instead of throwing from inside preprocessing
  one frame later.

### Added

- **`readModelInputTypes`, `tensorTypeFor`, `asFloat32Array`,
  `hasFloat16Array`** and the `DEFAULT_TENSOR_TYPE` constant, for callers
  driving `OrtSession` directly. `asFloat32Array` is the one to reach for when
  reading a raw output: it passes a `Float32Array` through and widens anything
  else.


## [0.8.1] - 2026-09-04

### Performance

- **`Probs.top5` selects five classes instead of ordering a thousand.** `_topK`
  allocated one index per class, sorted the whole array with a JS comparator,
  then kept five entries and discarded the rest — and `top5` and `top5conf` are
  separate getters over the same selection, so a caller reading both paid for it
  twice, once per frame in a camera loop.

  Partial selection keeps `k` slots ordered by insertion and scans the vector
  once: O(n·k), no allocation beyond the result. Measured on 1000 classes over
  2000 iterations, 134.5 µs became 1.5 µs for identical output. Each `k` is now
  computed once per instance and cached, which is what makes reading both
  getters cost one selection rather than two — the arrays handed back are the
  cached ones, so treat them as read-only.

  Ties still keep the lower class index first, matching the stable sort this
  replaced and therefore the Python SDK's `np.argsort(-data, kind="stable")`.
  `test/results.test.ts` pins that against the old full sort as an oracle over
  40 random vectors of integer-valued probabilities — integers so ties are
  common rather than theoretical.

  Web-only by design: the Python side sorts in C inside numpy, where this cost
  does not arise.

## [0.8.0] - 2026-09-04

### Changed

- **`Classifier` no longer applies a second softmax to a probability vector.**
  `applySoftmax` defaulted to `true`, but every Ultralytics classification export
  ends in a `Softmax` node, so the task was softmaxing an already-normalized
  vector. It is monotonic, which is why it survived: top-1 is unchanged and every
  confidence attached to it is wrong. Measured in the Python SDK against
  Ultralytics' own pipeline over the same file, the maximum absolute probability
  error went from `7.6e-07` to `0.82`.

  It now defaults to undefined, which reads the model's metadata and answers
  `false` for that family; passing a boolean still overrides.
  `classifier.appliesSoftmax` reports the choice.

- **`Classifier` picks its normalization from the model.** The default was the
  ImageNet mean and deviation for everybody, which is right for a
  torchvision-style model and wrong for an Ultralytics one — its classification
  head consumes raw `[0, 1]`. Loading a `YOLO(...).export(format="onnx")`
  classifier with the old default fed it a tensor it never saw in training, and
  nothing said so: no exception, no warning, a prediction of exactly the right
  shape that is simply worse.

  The answer was already in the file — every Ultralytics export stamps
  `author: Ultralytics` and `task: classify` into its metadata, the same block
  the class names already came from. The new `normalization` option defaults to
  `"auto"`, which reads it and picks: `"ultralytics"` (identity) for that export,
  `"imagenet"` for anything else. `"imagenet"`, `"ultralytics"` and `"none"` name
  the presets explicitly, `mean`/`std` still override, and passing both throws
  `RangeError` rather than silently preferring one. Supplying only one of
  `mean`/`std` now leaves the other at the preset value.
  `classifier.normalization` reports what is in effect.

  **This changes what an Ultralytics classifier is fed when loaded with the
  defaults.** Those models were being run degraded, so the change corrects them
  rather than breaking them.

  Mirrors the same change in `ort-vision-sdk` 0.9.0 (Python), including the
  build-time `fuse_detect_classify`.

### Fixed

- **A session asking only for `webgpu` on a device without it now runs, instead
  of failing to load.** Capability detection can rule out every requested
  provider, and handing ORT the unsatisfiable list makes `InferenceSession.create`
  reject with `no available backend found` — the page gets no inference at all
  rather than the slow-but-working fallback. The effective list now floors at
  `wasm`, which ORT-Web can always run, and the warning names it instead of
  claiming the session will run on `[]`. Found in a real Chromium, where
  `navigator.gpu` exists but yields no adapter; no amount of stubbed
  `navigator` in the unit tests reproduced it.

- **`OrtSession.providers` no longer names a provider this browser cannot run.**
  It held the result of `resolveProviders(...)` — the list that was *asked for* —
  and ORT-Web falls back in silence, so a page requesting `webgpu` on a device
  without it ran on WASM several times slower with nothing in the console.

  ORT-Web exposes no equivalent of Node's `getProviders()`, so the effective
  provider cannot be read back. What the browser does answer is whether the
  underlying API exists at all, and the new `detectProviders` uses that:
  `webgpu` survives only where `navigator.gpu` returns an adapter, `webnn` only
  where `navigator.ml` exists, and anything untestable is kept rather than
  guessed away. `providers` now reports that narrowed list — best-effort, so an
  entry means "not ruled out", not "confirmed" — and the requested list is
  preserved as the new `requestedProviders`. Naming a provider explicitly and
  not getting it emits a `console.warn`; the default list falling back stays
  quiet, which is what it is for.

  Mirrors the same fix in `ort-vision-sdk` 0.9.0 (Python), where ORT does report
  the effective list and it is read back directly.

- **The changelog's link table is no longer stuck at 0.7.0.** `[Unreleased]`
  compared against `web-v0.7.0`, so the shipped 0.7.1 read as unreleased work,
  and `[0.7.1]` had no link definition at all — it rendered as literal text.

### Documentation

- **`OUTPUT_BOXES` states which box a fused pipeline reports.** A file fused by
  `ort-vision-sdk` 0.9.0 or later reports the box that was actually classified,
  clamped to the image the crop came from; older files report the raw box, which
  draws a rectangle wider than the region the classifier saw. No runtime change
  on this side — the semantics live in the graph — but consumers drawing that
  rectangle need to know which file they have.

## [0.7.1] - 2026-08-14

### Fixed

- **A pipeline buffer that a consumer transferred away is replaced instead of
  written into.** `LetterboxPipeline` and `ResizePipeline` hold one
  `Float32Array` and hand the same one out every call, which is the whole point
  of them — but `ort.env.wasm.proxy` (ONNX Runtime in a worker) posts the input
  tensors with their `ArrayBuffer`s in the transfer list, and that **detaches**
  them on this side. A detached `Float32Array` is silently `0` long: the writes
  land nowhere and the next `InferenceSession.run` rejects with

  ```text
  Tensor's size(1228800) does not match data length(0).
  ```

  on every other call — the detached buffer throws, the throw leaves the claim
  outstanding, so the call after it allocates a fresh array and succeeds.
  Measured in Chromium against a 640×640 YOLO detector: run 1 ok (195 ms), run 2
  rejected, run 3 ok (206 ms).

  The buffer holder now treats a length that no longer matches the target as
  spent and allocates a replacement, so the cost is one allocation per transfer
  instead of a failure every second inference — and reuse still holds for every
  consumer that copies the tensor rather than transferring it. Nothing about the
  public shape changed: `run()` still reports `reused: true` when the returned
  data is the pipeline's own buffer.

  Without this, `env.wasm.proxy` is unusable with the built-in tasks, and that
  flag is the only way to keep inference off the browser's main thread — measured
  at 805 ms of frozen UI for one warm-up on a 32-core desktop, against 18 ms with
  the worker.

## [0.7.0] - 2026-08-08

### Added

- **`Classifier.warmup(runs = 1)`.** The classifier was the one task left
  without it — the documentation already claimed all four had it. The cost it
  moves is the same one the other three move (WebGPU compiling shaders, the WASM
  backend faulting in its arenas), and it lands worse here: an app running a
  detector and then a classifier could warm the first and not the second, so an
  unavoidable first-run cost sat right before the answer appears on screen.

- **`ResizePipeline`, the classification counterpart of `LetterboxPipeline`**
  (plus `resizeToTensorData`, its one-shot form, and `writePlanarFloat32`, the
  loop both pipelines share). A classifier stretches to the model's input rather
  than letterboxing into it — no padding, no scale to invert afterwards — so it
  could not reuse the letterbox path as it stands.

### Changed

- **`Classifier` preprocessing allocates nothing per frame and walks the image
  once.** It was still on the composable route (`resize` → `normalize` →
  `toCHW`), which allocates an `RGBImage` and two `Float32Array`s and scans each
  end to end: roughly 1.4 MB of fresh garbage per 224×224 `predict()`, produced
  exactly when a phone near its ONNX memory ceiling can least afford it. It now
  goes through `ResizePipeline`, which resizes with one `drawImage` and writes
  normalized planar float32 into a buffer held across calls.

  **The output is bit-identical** to the composable path — asserted value by
  value against `normalize` → `toCHW`, including the `mean=[0,0,0]`,
  `std=[1,1,1]` configuration an Ultralytics `-cls` export uses, where the old
  route walked the whole buffer and allocated another one to change no value at
  all.

### Fixed

- **The web reference stopped listing `decodeYoloV8`, `decodeYoloV8Anchors` and
  `decodeYoloV8Seg`.** They were removed in 0.6.0; the page kept advertising
  them as current API. It documents both preprocessing pipelines now.

## [0.6.1] - 2026-08-08

### Fixed

- **The threshold quoted in a `NoDetectionsError` now reads the same in both
  SDKs.** This side rendered a whole threshold as `confThreshold=1` where the
  Python SDK rendered `conf_threshold=1.0`, and wrote `0.0000001` where Python
  switched to `1e-07`. A fused pipeline is built once and runs under both
  runtimes from the same file, so the two SDKs were describing one run with two
  different numbers. Both sides now render six decimals with the trailing zeros
  trimmed, and the same table in both test suites fails if either side drifts.

- **The changelog's link table is no longer stuck at 0.2.0.** `[Unreleased]`
  compared against `web-v0.2.0`, so following it showed four releases of shipped
  history as unreleased work, and `[0.3.0]` through `[0.6.0]` had no link
  definition at all — they rendered as literal `[0.6.0]` text. The table is
  rebuilt through 0.6.1. `[0.1.0]` loses its definition on purpose: no
  `web-v0.1.0` tag was ever pushed, so that link was a 404.

## [0.6.0] - 2026-08-07

### Added

- **`DetectClassify` runs through the fused letterbox pipeline, and can be
  warmed up.** It was written against the pre-`LetterboxPipeline` preprocessing
  and would otherwise have been the only task left on the slow path — and the
  only one unable to pay its shader compilation up front, which is the task that
  needs it most: two models plus the bridge compile on the first inference.

- **`raiseOnEmpty` — opt in to treating an empty result as an error.** Mirrors
  the Python SDK: `Detector`, `Segmenter` and `DetectClassify` resolve to an
  empty envelope by default, and throw the new `NoDetectionsError` when the flag
  is set. Available on the construction options and as a per-call override, with
  the same message — which names the threshold that applied, plus the image and
  the class filter when either narrowed the search.

  ```typescript
  const det = await Detector.create("/models/yolov8n.onnx", {
    confThreshold: 0.7,
    raiseOnEmpty: true,
  });
  await det.predict("/img.jpg");
  // NoDetectionsError: No detections in /img.jpg: nothing cleared confThreshold=0.7.
  ```

- **`DetectClassify` — run a fused detect→classify pipeline in the browser.**
  A pipeline built by the Python SDK's `ort_vision_sdk.compose` (0.7.0) already
  contains both models plus the crop-and-resize bridge between them. That matters
  more in a tab than anywhere else: two models mean two `.onnx` downloads, two
  WASM/WebGPU session initializations, and a per-crop round trip through
  JavaScript to slice, resize and restack the regions before the second model can
  see them. A fused pipeline has one download, one session, and no round trip.

  ```typescript
  import { DetectClassify } from "@mauriciobenjamin700/ort-vision-sdk-web";

  const pipeline = await DetectClassify.create("/models/pipeline.onnx");
  for (const d of (await pipeline.predict("/images/flock.jpg"))[0]) {
    console.log(d.name, d.conf, d.classification?.name);
  }
  ```

- **`readFusionSpec()` and the pipeline contract** (`FusionSpec`, `CropSource`,
  the `INPUT_*` / `OUTPUT_*` names, `METADATA_PREFIX`). The letterbox resolution,
  the crop size, whether the classifier output still needs a softmax and the class
  names of both stages are read out of the model's own `ovs.` metadata — the same
  keys, encodings and fallbacks the Python side writes. A pipeline fused once
  therefore behaves identically in both runtimes, off the same file.

- **`DetectionResult.classification`** (optional, absent for a plain detector) and
  the `DetectClassifyResults` envelope, which carries `names` and
  `classifierNames` separately because the two stages have unrelated label spaces.

- **`FusionError`** and `parseNames()`, split out of `modelNames()` so both class
  maps of a pipeline can be parsed with the same reader.

- **`warmup()` on `Detector` and `Segmenter`.** The first inference of a session
  is not representative: WebGPU compiles its shaders on it and the WASM backend
  faults in its arenas, so on a phone the first frame can take seconds while
  every later frame takes tens of milliseconds. `await det.warmup()` runs the
  model once on a zero tensor, moving that cost to wherever the user is already
  watching a spinner.

- **`LetterboxPipeline`, exported.** The fused preprocessing path the tasks now
  take, available to a custom pipeline that wants the same allocation-free
  behaviour. `letterboxToTensorData` is the one-shot form.

### Changed

- **Preprocessing is ~2x faster and allocates nothing per frame.** Chaining the
  composable primitives cost eleven full-buffer passes and six large allocations
  per frame: `getImageData` → RGBA→RGB → RGB→RGBA → `putImageData` →
  `drawImage` → `getImageData` → RGBA→RGB → fill → row copies → `toFloat32` →
  `toCHW`. The tasks now go through `LetterboxPipeline`, which collapses the
  second half into one `drawImage` — resizing *and* positioning the content
  inside the padded target in a single accelerated operation — plus one loop
  that reads the resulting RGBA and writes planar float32 straight into a buffer
  reused across frames.

  Measured in Chromium, median of 31 runs, letterboxing into 640x640:

  | Source | Before | After | Speedup |
  | --- | --- | --- | --- |
  | 1920x1080 | 19.8 ms | 10.7 ms | 1.85x |
  | 1280x720 | 13.8 ms | 7.8 ms | 1.77x |
  | 640x480 | 6.8 ms | 3.1 ms | 2.19x |

  **The output is bit-identical**, verified in a real browser against the
  primitive-chained path across four source sizes — maximum difference 0.

  The primitives are unchanged and still exported: they are what makes a custom
  pipeline writable. Only the path the built-in tasks take has changed.

- **The preprocessing canvas is created with `willReadFrequently`.** It is read
  back with `getImageData` on every frame, which is what the hint exists for.
  Measured effect on speed in Chromium: none beyond noise. What it removes is
  the `Canvas2D: Multiple readback operations using getImageData are faster with
  the willReadFrequently attribute set to true` warning the browser was printing
  into every consumer's console, once per frame.

### Removed

- **`decodeYoloV8`, `decodeYoloV8Anchors`, `decodeYoloV8Seg` and the
  `DecodeYoloV8*Options` type aliases are gone.** Deprecated in 0.2.0 with
  "will be removed in 0.4.0", and still shipping at 0.5.1. Use `decodeYolo`,
  `decodeYoloAnchors`, `decodeYoloSeg` and their `DecodeYolo*Options` types:
  same functions, honest names, since the decoder covers every anchor-free YOLO
  head from v8 through v12.

  `test/deprecations.test.ts` now guards the removal rather than the
  deprecation, so a re-add fails loudly.

### Fixed

- **A custom model with no baked-in `names` no longer fails to create.** Same
  defect as the Python SDK: the fallback was the 80-name COCO preset, so a
  3-class detector threw `Resolved 80 labels but the model has 3 classes`.
  Labels now come up as `class_0`, `class_1`, ..., and the COCO preset applies
  only when the model really does have 80 classes. `defaultLabels` is exported.

- **A model URL that cannot be fetched for its metadata now says so.** The
  fallback — hand the URL to ORT and let it load the model itself — is right,
  but it was silent, and the symptom it produces is remote from the cause:
  class names come back as `class_0`, `class_1`, ... with nothing explaining
  why. It warns now, and names `labels` as the way out.

- **Score ties in `nms` and `batchedNms` break by index explicitly.** Both
  relied on `Array.prototype.sort` being stable to order tied scores. It is, in
  every engine that matters, but leaning on it left the tie behaviour implicit —
  and in `batchedNms` the surviving order also depended on `Map` insertion order,
  which the Python SDK (iterating classes in sorted order) does not share. The
  comparators now fall back to `a - b`, so a tie resolves to the lowest index on
  both sides, matching `torchvision`.

  Only exact ties are affected. The Python SDK was the one actually producing a
  different survivor — it visited ties in descending index order — and this is
  the other half of that fix.

### Notes

- Fusing models stays a Python-side build step; there is no ONNX protobuf writer
  here and no reason for one. The browser only loads the result.
- ORT Web returns `int64` outputs as `BigInt64Array`. The pipeline's class ids and
  detection count are widened to `number` internally, so no caller has to handle
  `BigInt`.

### Internal

- **Parity tests against shared fixtures** (`test/parity.test.ts`, reading
  `fixtures/parity/` at the repository root). They feed the web implementation
  the same inputs the Python SDK was given and require the same outputs, with
  mask bitmaps compared pixel for pixel. Two published artifacts promising the
  same numbers had nothing checking the promise; this is that check, and it
  found a mask-resampling divergence on its first run (fixed on the Python
  side, see that package's changelog).

## [0.5.1] - 2026-08-05

### Fixed

- **A model no longer costs twice its size at the peak of session creation.**
  Reading the metadata map (0.5.0) fetches a URL model into a `Uint8Array`, and
  that read sat *after* `InferenceSession.create` — so the JavaScript buffer
  stayed reachable while ORT copied the model into its WASM heap and allocated
  the graph and the weights on top of it. A 5 MB `.onnx` therefore held 5 MB of
  JS heap plus 5 MB of WASM heap plus the weights at the same instant. On a phone
  loading two models that was enough for ORT's allocator to give up with
  `Can't create a session. failed to allocate a buffer of size 5355557`.

  The metadata is now read before the session is built, so the buffer is
  collectable as soon as ORT has copied it. `test/session.test.ts` pins the order.

  `readMetadata: false` remains the escape hatch for a device that cannot afford
  the bytes at all: ORT loads from the URL and nothing in the SDK ever holds the
  model. Only the class names are lost — the input size still comes from the
  graph — so that route has to pass `labels` itself.

## [0.5.0] - 2026-08-03

### Added

- **Tasks read their class names off the model, matching the Python SDK.**
  `labels` is now optional on all three tasks: when omitted, the names the
  exporter baked into the model are used (Ultralytics writes them as `names` in
  the metadata map), and only a model carrying none falls back to the COCO
  preset for detection/segmentation or generated `class_<id>` labels for
  classification. Passing `labels` still wins, for a model whose names are
  wrong or absent.

  ```typescript
  const det = await Detector.create("/models/detect.onnx");
  console.log(det.labels); // ["ocular-mucosa"] — from the model, not a preset
  ```

  This also fixes a trap: a single-class detector used to **fail** without an
  explicit `labels`, because the 80-name COCO default disagreed with its class
  count.

- **`numClasses` is inferred from the declared output shape.** A YOLO head
  declares `(B, 4 + nc, N)` and a classifier `(B, nc)`, so the count no longer
  has to be supplied. Passing it still validates the labels against the model.

- **`OrtSession.metadata`** exposes the model's custom metadata map (`names`,
  `task`, `imgsz`, ...). `onnxruntime-web` does not surface that map — unlike
  Python's `custom_metadata_map` — so it is read from the model's own bytes at
  load time by walking `metadata_props` in the ModelProto. A truncated or
  unexpected file yields an empty map instead of an error, and every caller
  falls back to what it was given.

- **`OrtSession.outputShapes` / `.outputShape`**, the shapes the graph declares
  for its outputs, with dynamic axes as `null` — the same treatment
  `inputShapes` already got.

- **`detectionNumClasses`, `classificationNumClasses`, `readModelMetadata`,
  `modelNames`**: the pure helpers behind the above, exported for anyone
  assembling their own pipeline.

### Changed

- **A URL model is fetched by the SDK instead of by ORT**, so its bytes are
  available to read metadata from. It is the same single download, and
  `readMetadata: false` on the session options restores the previous path (ORT
  fetches the URL, `metadata` stays empty). A failed fetch falls back to handing
  ORT the URL, so a model that ORT could load still loads.

## [0.4.0] - 2026-08-03

### Added

- **Tasks read their input resolution off the model instead of trusting
  configuration.** `Classifier`, `Detector` and `Segmenter` now ask the ONNX
  graph what shape it declares and preprocess to that. The resolution a session
  must be fed at is a property of the export — feeding a 640x640 tensor to a
  graph exported at 224x224 makes ORT abort mid-run with:

  ```text
  Inference failed: failed to call OrtRun(). ERROR_CODE: 2, ERROR_MESSAGE: Got
  invalid dimensions for input: images for the following indices index: 2
  Got: 640 Expected: 224
  ```

  A caller had no way to see that coming: the number lives in the file. So it is
  read from there now.

  ```typescript
  // An Ultralytics -cls export is 224; nothing to configure, nothing to get wrong
  const clf = await Classifier.create("/models/classify.onnx", { labels: LABELS });
  console.log(clf.inputSize); // [224, 224]
  ```

  `inputSize` is now a *fallback*, used only when the graph leaves its spatial
  axes dynamic. Passing a size that contradicts a static graph logs a warning
  and the graph wins — honoring the caller there would only turn a fixable
  mismatch into a failed run.

- **`inputSize` getter on every task**, so callers can read back the resolution
  inference actually runs at rather than the one they asked for.

- **`OrtSession.inputShapes` / `OrtSession.inputShape`** expose what the graph
  declares, with dynamic axes as `null`. Empty when the runtime reports no
  metadata (`onnxruntime-web` older than 1.21).

- **`OrtSession.release()`** frees the native session. Needed whenever a session
  is discarded while the page lives on — rebuilding a task at a different input
  size, swapping in a newer model — which previously required reaching into
  `session.raw`.

- **`declaredShapesFrom`, `spatialInputSize`, `resolveInputSize`** (plus the
  `DeclaredShape` / `DeclaredDim` types): the pure helpers behind the above,
  exported so callers building their own pipeline can reuse the same precedence
  rules without importing `onnxruntime-web` types themselves.

## [0.3.0] - 2026-08-02

### Added

- **`predict()` now reports where the time went.** Every `Results` envelope
  already carried a `speed` field, mirroring Ultralytics' `results[0].speed` —
  and it was always empty, because no task ever filled it. `Classifier`,
  `Detector` and `Segmenter` now time each stage and hand the breakdown to the
  envelope:

  ```typescript
  const results = await det.predict("/images/street.jpg");
  console.log(results[0].speed);
  // { load: 84.2, preprocess: 11.7, inference: 118.9, postprocess: 6.4 }
  ```

  Four keys instead of Ultralytics' three: `preprocess`, `inference` and
  `postprocess` measure the same boundaries Ultralytics does, and `load` covers
  the fetch/decode this SDK performs inside `predict()` — on a cold cache it
  dominates everything else, and folding it into `preprocess` would misreport
  where the cost is.

  New exports `Speed` (the four-key breakdown) and `SpeedTimer` (the stage
  accumulator) let callers time their own pipeline stages around the SDK calls
  using the same boundaries.

### Changed

- `Results.speed` is typed `Readonly<Speed>` instead of
  `Readonly<Record<string, number>>`, so `speed.inference` is a `number` rather
  than `number | undefined`. Envelopes built by hand default to all-zeros.

### Deprecated

- The `decodeYoloV8` / `decodeYoloV8Anchors` / `decodeYoloV8Seg` aliases were
  announced for removal in `0.3.0`. They survive this release — dropping them
  would break `tempest-react-sdk`, which re-exports all three from its vendored
  copy. The warning now points at `0.4.0`.

## [0.2.2] - 2026-05-31

### Changed

- README now links to the bilingual (PT-BR + EN-US) documentation site on
  GitHub Pages (<https://mauriciobenjamin700.github.io/ort-vision-sdk/>) so the
  npm package page points readers to the full guide and API reference.
  Documentation-only release; no public API changes.

## [0.2.1] - 2026-05-03

First **published** release on npm. The previous `0.2.0` tag never produced a
package because the CI smoke-install step still referenced the old
`@ort-vision-sdk/web` scope after the rename to
`@mauriciobenjamin700/ort-vision-sdk-web`. No public API changes.

### Changed

- README rewritten with badges, GitHub repo links, npm install snippets and
  imports updated to the new `@mauriciobenjamin700/ort-vision-sdk-web` scope.

### Fixed

- CI smoke-install step now captures the packed tarball name dynamically and
  resolves the package name via `package.json`, so it survives future
  package-name changes.

## [0.2.0] - 2026-05-02

This release brings the public API in line with the Ultralytics / PyTorch
idiom, mirroring the Python `ort-vision-sdk` 0.2.0 changes.

### Added

- **Per-image `Results` envelopes** (`DetectionResults`, `ClassificationResults`,
  `SegmentationResults`) returned by every `predict()` call as a 1-element
  array, mirroring `YOLO("img.jpg")`. Each envelope holds:
  - `boxes` / `probs` / `masks` — bulk typed-array views with Ultralytics-style
    accessors (`xyxy`, `xywh`, `xyxyn`, `xywhn`, `cls`, `conf`, `data`,
    `top1`, `top1conf`, `top5`, `top5conf`).
  - `detections` — array of per-instance objects (the previous return type).
  - `names` — `Record<number, string>` matching `model.names`.
  - `origImg`, `origShape`, `path`, `speed`.
  - `[Symbol.iterator]` — `for (const d of results[0])` works directly.
- **Ultralytics-style aliases** on `BoundingBox`, `ClassProbability`,
  `ClassificationResult`, `DetectionResult`, `SegmentationResult`:
  `cls`, `conf`, `name`, `box`, `xyxy`, `xywh` (center coords),
  plus `xyxyn(origShape)` / `xywhn(origShape)` methods on `BoundingBox`.
- **`call(image)` method** on every task class — delegates to `predict()`,
  for parity with PyTorch `nn.Module.__call__`.
- **`names: Record<number, string>` getter** on every task class alongside
  `labels: readonly string[]`.
- **`batchedNms(boxes, scores, idxs, iouThreshold)`** matching
  `torchvision.ops.batched_nms`.
- **Generic YOLO decoder names**: `decodeYolo`, `decodeYoloAnchors`,
  `decodeYoloSeg` — same code, accurate name (covers v8/v9/v10/v11/v12).
- **Preprocess helpers** mirroring torchvision/OpenCV:
  - `toTensor(image)` → CHW `Float32Array / 255` (ToTensor parity).
  - `fromCv2(bgr, w, h)` / `toCv2(image)` — channel-order bridges.
- **Explicit `head` option** on `Detector.create()` and `Segmenter.create()`
  — caller declares which decoder family the model uses (`"yolo"` for
  detect heads of v8/v9/v10/v11/v12/v26; `"yolo-seg"` for the matching seg
  heads). The SDK does **not** auto-detect — passing an unsupported head
  throws. New types `DetectorHead`, `SegmenterHead`.
- **`classes` filter** on `Detector.predict()`/`call()` and
  `Segmenter.predict()`/`call()` predict-options — keeps only results
  whose `classId` is in the supplied array, matching Ultralytics'
  `model.predict(img, classes=[0, 16])`.

### Changed

- `Detector.predict(img)` now returns `Promise<DetectionResults[]>` (1
  element) instead of `Promise<DetectionResult[]>`. Iterate the envelope
  to recover the old shape: `for (const d of (await det.predict(img))[0]) ...`.
- `Classifier.predict(img)` now returns `Promise<ClassificationResults[]>`.
- `Segmenter.predict(img)` now returns `Promise<SegmentationResults[]>`.
- The detection decoder is funnelled through `batchedNms` instead of an
  inline per-class loop.

### Deprecated

- `decodeYoloV8`, `decodeYoloV8Anchors`, `decodeYoloV8Seg` — log a one-time
  `console.warn` and delegate to the generic `decodeYolo*` versions.
  Will be removed in 0.3.0. The corresponding option types
  (`DecodeYoloV8Options`, `DecodeYoloV8AnchorsOptions`,
  `DecodeYoloV8SegOptions`) are now type aliases of the new names.

### Migration

```typescript
// Before (0.1.0)
const detections = await det.predict("street.jpg");
for (const d of detections) {
  console.log(d.classId, d.className, d.confidence, d.bbox.asXyxy());
}

// After (0.2.0)
const results = await det.predict("street.jpg");  // length 1
const r = results[0];

// Per-instance entries (legacy fields still present):
for (const d of r) {
  console.log(d.classId, d.className, d.confidence, d.bbox.asXyxy());
}
// or with the new short aliases:
for (const d of r) {
  console.log(d.cls, d.name, d.conf, d.box.xyxy);
}

// Bulk typed-array access (matches Ultralytics):
console.log(r.boxes.xyxy, r.boxes.cls, r.boxes.conf, r.names);
```

## [0.1.0] - 2026-05-02

### Added

- Initial alpha release.
- `Classifier` and `Detector` task classes wrapping `onnxruntime-web` sessions.
- Browser-friendly image loading (`loadImage`) accepting URLs, `Blob`, `File`, `HTMLImageElement`, `HTMLCanvasElement`, `OffscreenCanvas`, `ImageBitmap`, `ImageData`, and `RGBImage`.
- Preprocessing helpers: `letterbox`, `resize`, `normalize`, `toCHW`, `toFloat32`, `toFloat32Tensor`.
- Postprocessing helpers: `softmax`, `topK`, `decodeYoloV8`, `nms`.
- Execution-provider resolution defaulting to `["webgpu", "wasm"]`.
- Public types mirroring the Python SDK: `BoundingBox`, `ClassProbability`, `ClassificationResult`, `DetectionResult`, `RGBImage`.

[Unreleased]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.15.0...HEAD
[0.15.0]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.14.0...web-v0.15.0
[0.14.0]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.13.0...web-v0.14.0
[0.13.0]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.12.0...web-v0.13.0
[0.12.0]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.11.0...web-v0.12.0
[0.11.0]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.10.0...web-v0.11.0
[0.10.0]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.9.1...web-v0.10.0
[0.9.1]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.9.0...web-v0.9.1
[0.9.0]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.8.1...web-v0.9.0
[0.8.1]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.8.0...web-v0.8.1
[0.8.0]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.7.1...web-v0.8.0
[0.7.1]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.7.0...web-v0.7.1
[0.7.0]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.6.1...web-v0.7.0
[0.6.1]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.6.0...web-v0.6.1
[0.6.0]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.5.1...web-v0.6.0
[0.5.1]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.5.0...web-v0.5.1
[0.5.0]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.4.0...web-v0.5.0
[0.4.0]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.3.0...web-v0.4.0
[0.3.0]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.2.2...web-v0.3.0
[0.2.2]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.2.1...web-v0.2.2
[0.2.1]: https://github.com/mauriciobenjamin700/ort-vision-sdk/compare/web-v0.2.0...web-v0.2.1
[0.2.0]: https://github.com/mauriciobenjamin700/ort-vision-sdk/releases/tag/web-v0.2.0
