# `.ort` Export, FP16 and Variant Benchmark — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add three Python-only build-time functions (`export_ort`, `convert_to_fp16`, `benchmark_model`) and a `make mobile-variants` target that builds and measures the variant matrix the famachapp Flutter app can load on-device.

**Architecture:** Each function is its own module next to `optimize.py`/`quantize.py`, imports heavy deps lazily, and is re-exported from the package root as `PYTHON_ONLY`. Task resolution (metadata `task` → `Detector`/`Segmenter`/`Classifier`) is extracted from `quantize.py` into a shared helper both `quantize_model` and `benchmark_model` use. The script composes the functions; the functions never print.

**Tech Stack:** Python ≥ the package floor, onnxruntime 1.28 (venv), `onnxruntime.tools.convert_onnx_models_to_ort`, `onnxruntime.transformers.float16`, `onnx`, pytest, MkDocs bilingual.

**Spec:** `specs/2026-12-11-ort-mobile-export-design.md`

## Global Constraints

- Branch `feat/ort-mobile-export`. Commits conventional, **no** `Co-Authored-By` line (user rule overrides harness).
- Paths: package `sdk-python/src/ort_vision_sdk/`, tests `sdk-python/tests/`, interpreter `sdk-python/.venv/bin/python`. Never run python with cwd inside `sdk-python/src/ort_vision_sdk/`.
- Docstrings Google style, **English** (published package); zero inline comments; everything typed; double quotes; files < 1000 lines.
- Root re-export uses both `from x import Y as Y` **and** `__all__`.
- Every new root export goes into `PYTHON_ONLY` in `sdk-python/tests/test_public_surface.py` with a written reason. `sdk-js-web/` is not touched; each commit body says "Python-only build step; web unchanged by design (spec phase 1)."
- New extra in `sdk-python/pyproject.toml`: `mobile = ["onnx>=1.16.0"]`, with a comment in the style of `[quantize]`. Both `export_ort` and `convert_to_fp16` raise `ImportError` naming `pip install "ort-vision-sdk[mobile]"` when `onnx` is missing.
- Conversion runs with the venv's onnxruntime (1.28). Nothing pins or switches ORT versions.
- `export_ort` exposes no `level`; style values are exactly `"fixed"` and `"runtime"`; `target_platform="arm"` always.
- Gate before every commit of `src/`: `make validate-python`. Docs: `~/.pyenv/versions/3.13.4/bin/mkdocs build --strict`.
- Stage in one shell call, commit in the next (parity hook judges the index).
- Public-surface rule: each of Tasks 2–4 updates, **in its own commit**, `README.md`, `docs/referencia/python.md` + `.en.md`, and `sdk-python/CHANGELOG.md` `## [Unreleased]` → `### Added` for the names it exports (Task 2 also `docs/instalacao.md` + `.en.md` for `[mobile]`). Task 6 adds only the guide page and nav.

## Review Focus

1. `ORT_CONVERT_ONNX_MODELS_TO_ORT_OPTIMIZATION_LEVEL` already set in the user's environment → converter renames outputs (`.basic.ort`); `export_ort` must still find and return them (glob, not hard-coded names). Test in Task 3.
2. `output` inside a directory that doesn't exist yet, or an existing `output` → parents created, file overwritten. Test in Task 3.
3. Passing an `.ort` file (or any non-`.onnx`) to `export_ort` → clear `ValueError`, not a converter traceback. Test in Task 3.
4. `benchmark_model` with empty `images`, `runs < 1` or `warmup < 0` → `ValueError` before loading the model. Test in Task 4.
5. The converter's `print` chatter leaks into the caller's stdout → `export_ort` is silent. Test in Task 3 (`capsys`).

---

### Task 1: Shared task resolution

**Files:**
- Create: `sdk-python/src/ort_vision_sdk/tasks/factory.py`
- Modify: `sdk-python/src/ort_vision_sdk/quantize.py` (`_task_preprocess`, `QuantizeTask`)
- Modify: `sdk-python/src/ort_vision_sdk/tasks/__init__.py` (re-export)
- Test: `sdk-python/tests/test_task_factory.py`

**Interfaces:**
- Produces:
  - `TaskName = Literal["detect", "segment", "classify"]`
  - `build_task(model: str | Path, task: TaskName | None = None, *, providers: list[str] | None = None) -> Detector | Segmenter | Classifier` — `None` reads metadata `task`; raises `ValueError` with the exact message currently in `_task_preprocess` for undeclared/unsupported tasks. `providers=None` → `["cpu"]`.
  - `quantize.QuantizeTask` stays a public name, defined as `QuantizeTask = TaskName`.
- `build_task` is **not** a root export (internal; not in `ort_vision_sdk.__all__`).

- [ ] **Step 1: Write failing tests** in `test_task_factory.py`:
  - `test_reads_task_from_metadata`: `isinstance(build_task(MODELS/"tiny_detector.onnx"), Detector)`; same for `tiny_segmenter.onnx` → `Segmenter`, `tiny_classifier.onnx` → `Classifier`.
  - `test_explicit_task_wins`: `build_task(MODELS/"tiny_detector_no_metadata.onnx", "detect")` is a `Detector`.
  - `test_undeclared_task_raises`: `pytest.raises(ValueError, match="Pass task=")` on `tiny_detector_no_metadata.onnx` with `task=None`.
  - `test_unknown_task_raises`: `pytest.raises(ValueError, match="task must be")` with `task="pose"`.
- [ ] **Step 2:** `sdk-python/.venv/bin/python -m pytest sdk-python/tests/test_task_factory.py -v` → FAIL (`ModuleNotFoundError`).
- [ ] **Step 3:** Implement `build_task` (metadata read via a CPU `InferenceSession` exactly as `_task_preprocess` does now); rewrite `_task_preprocess` to call `build_task(model, task, providers=["cpu"])`, then `_require_float32`, keeping its return contract.
- [ ] **Step 4:** Run `test_task_factory.py` and `test_quantize.py` → PASS.
- [ ] **Step 5:** `make validate-python`, then commit `ref: extract task resolution from quantize_model`.

---

### Task 2: `convert_to_fp16` + `[mobile]` extra

**Files:**
- Create: `sdk-python/src/ort_vision_sdk/fp16.py`
- Modify: `sdk-python/src/ort_vision_sdk/__init__.py`, `sdk-python/pyproject.toml`, `sdk-python/tests/test_public_surface.py`, `scripts/prepare_browser_bench.py` (delete local `to_fp16`, import `convert_to_fp16`)
- Test: `sdk-python/tests/test_fp16.py`

**Interfaces:**
- Produces: `convert_to_fp16(model: str | Path, output: str | Path) -> Path` — `convert_float_to_float16(onnx.load(model), keep_io_types=True)`, `onnx.save`, returns `Path(output)`; creates `output.parent`; `FileNotFoundError` for missing `model`.

- [ ] **Step 1: Write failing tests:**
  - `test_keeps_float32_io`: on `tiny_classifier.onnx`, the output session's `get_inputs()[0].type == "tensor(float)"` and same for outputs.
  - `test_weights_are_half`: `any(init.data_type == onnx.TensorProto.FLOAT16 for init in onnx.load(out).graph.initializer)`.
  - `test_metadata_survives`: output `custom_metadata_map["names"] == "{0: 'ant', 1: 'bee', 2: 'cow', 3: 'doe'}"` and `["task"] == "classify"`.
  - `test_predictions_close_to_fp32`: `Classifier` top-1 equal and probabilities `np.allclose(..., atol=1e-2)` on the same fixed image used by `test_e2e_onnx.py`'s classifier tests.
  - `test_missing_onnx_raises_import_error`: `monkeypatch.setitem(sys.modules, "onnx", None)` → `pytest.raises(ImportError, match=r"ort-vision-sdk\[mobile\]")`.
  - `test_missing_model_raises`: `FileNotFoundError`.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement `fp16.py` (module docstring: build step, why `keep_io_types`, needs `[mobile]`); add extra; root re-export; `PYTHON_ONLY["convert_to_fp16"] = "Build-time step driving ONNX Runtime's Python float16 converter, which needs onnx; the converted .onnx runs on both SDKs."`; switch the bench script import.
- [ ] **Step 4:** Run `test_fp16.py` + `test_public_surface.py` → PASS.
- [ ] **Step 5:** `make validate-python`; commit `feat(python): add convert_to_fp16 and the [mobile] extra`.

---

### Task 3: `export_ort`

**Files:**
- Create: `sdk-python/src/ort_vision_sdk/ort_format.py`
- Modify: `__init__.py`, `test_public_surface.py`
- Test: `sdk-python/tests/test_ort_format.py`

**Interfaces:**
- Produces:
  - `OrtOptimizationStyle = Literal["fixed", "runtime"]`
  - `@dataclass(frozen=True) class OrtExport: model: Path; operators_config: Path`
  - `export_ort(model: str | Path, output: str | Path, *, style: OrtOptimizationStyle = "fixed") -> OrtExport`
- Behaviour: `FileNotFoundError` if missing; `ValueError` if suffix ≠ `.onnx` or bad `style`; copy input into a `TemporaryDirectory` (`in/`), call `convert_onnx_models_to_ort(in_path, out_dir, optimization_styles=[style], target_platform="arm")` under `contextlib.redirect_stdout(io.StringIO())`; pick the single `*.ort` and single `*.config` in `out_dir` by glob; move to `output` and `output.with_suffix(".required_operators.config")`, creating parents and overwriting. Module docstring states: why `fixed` vs `runtime`, why no `level` (process-global env var), what `"arm"` changes (`session.qdqisint8allowed`, INT8 only), runtime must be ≥ converter version, needs `[mobile]`.

- [ ] **Step 1: Write failing tests** (parametrize `style` over `"fixed"`, `"runtime"` where noted):
  - `test_writes_ort_and_config` [both]: both paths exist, `model.suffix == ".ort"`, config name ends `.required_operators.config`.
  - `test_metadata_survives` [both]: on `tiny_detector.onnx`, `.ort` session metadata has `task == "detect"`, `names == "{0: 'cat', 1: 'dog', 2: 'bird'}"`, `imgsz == "[64, 64]"`.
  - `test_predictions_match_onnx` [both]: for `tiny_detector`, `tiny_segmenter`, `tiny_classifier`, the task built on the `.ort` returns the same classes and `np.allclose` boxes/scores/probabilities as on the `.onnx` for the fixed e2e image.
  - `test_is_silent` (Review 5): `capsys.readouterr().out == ""`.
  - `test_honours_external_level_env` (Review 1): `monkeypatch.setenv("ORT_CONVERT_ONNX_MODELS_TO_ORT_OPTIMIZATION_LEVEL", "basic")` → still returns existing `output`/config at the requested paths.
  - `test_creates_parents_and_overwrites` (Review 2): output in `tmp_path/"a"/"b"/"m.ort"`; call twice; second call succeeds.
  - `test_rejects_non_onnx` (Review 3): passing the produced `.ort` → `ValueError, match=r"\.onnx"`.
  - `test_rejects_bad_style`: `style="all"` → `ValueError`.
  - `test_missing_onnx_raises_import_error`: as in Task 2.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement; root re-export `export_ort`, `OrtExport`, `OrtOptimizationStyle`; `PYTHON_ONLY` entries, reason: "Build-time .onnx→.ort conversion for ORT Mobile via ONNX Runtime's Python tools; the web SDK does not load .ort (spec phase 2)."
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** `make validate-python`; commit `feat(python): add export_ort for ORT Mobile`.

---

### Task 4: `benchmark_model`

**Files:**
- Create: `sdk-python/src/ort_vision_sdk/benchmark.py`
- Modify: `__init__.py`, `test_public_surface.py`
- Test: `sdk-python/tests/test_benchmark.py`

**Interfaces:**
- Consumes: `build_task` (Task 1); `Stage`, `STAGES` from `core/timing.py`.
- Produces:
  - `@dataclass(frozen=True) class StageStats: p50: float; p95: float`
  - `@dataclass(frozen=True) class BenchmarkReport: model: Path; size_bytes: int; session_ms: float; stages: dict[Stage, StageStats]; total: StageStats; runs: int; providers: list[str]; ort_version: str`
  - `benchmark_model(model: str | Path, images: Sequence[ImageInput], *, task: TaskName | None = None, runs: int = 50, warmup: int = 5, providers: list[str] | None = None) -> BenchmarkReport`
- Behaviour: validate args first (Review 4); `session_ms` = wall time of `build_task`; images decoded once up front (so `load` reflects in-memory arrays — document this) and cycled; `warmup` calls discarded; per-run stage values from `predict(...)[0].speed`; `total` = per-run sum of stages; percentiles `np.percentile(..., [50, 95])`; `providers` from `task.session.raw.get_providers()`; `ort_version = onnxruntime.__version__`.

- [ ] **Step 1: Write failing tests:**
  - `test_report_shape`: `benchmark_model(MODELS/"tiny_detector.onnx", [square_image], runs=3, warmup=1)` → `set(r.stages) == set(STAGES)`, `r.runs == 3`, every `p50 <= p95`, all `>= 0`, `r.size_bytes == path.stat().st_size`, `"CPUExecutionProvider" in r.providers`, `r.ort_version == onnxruntime.__version__`.
  - `test_accepts_ort_and_fp16_variants`: run on outputs of `export_ort` and `convert_to_fp16` of `tiny_classifier.onnx` without error.
  - `test_task_inferred_and_explicit`: no-metadata detector needs `task="detect"`; without it → `ValueError, match="Pass task="`.
  - `test_rejects_bad_args` (Review 4): `images=[]`, `runs=0`, `warmup=-1` → `ValueError`, and with `model` pointing at a nonexistent path the arg error still wins (proves validation precedes loading).
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement; re-export `benchmark_model`, `BenchmarkReport`, `StageStats`; `PYTHON_ONLY` reason: "Build-time comparison of model variants on native ORT; browser measurement lives in bench/browser."
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** `make validate-python`; commit `feat(python): add benchmark_model for variant comparison`.

---

### Task 5: `mobile-variants` script and target

**Files:**
- Create: `scripts/mobile_variants.py`
- Modify: `Makefile` (target near `bench-browser-models`), `.gitignore` (`bench/mobile/`)

**Interfaces:**
- Consumes: `optimize_model`, `quantize_model`, `convert_to_fp16`, `export_ort`, `benchmark_model`.
- CLI: `--model PATH --image PATH [--calibration DIR] [--set NAME] [--runs 50] [--task detect|segment|classify]`. Output dir `bench/mobile/<set or "default">/`.
- Writes: `model.onnx` (copy), `model.opt.onnx`, `model.int8.onnx`, `model.fp16.onnx`; for each, `<name>.ort` + config via `export_ort(style="fixed")`; `report.json` = list of `dataclasses.asdict(report)` (paths as str) plus top-level `ort_version`; stdout table with columns `variant | size KB | session ms | inference p50/p95 | total p50/p95`.
- Make: `mobile-variants: ## Gera e mede as variantes .onnx/.ort: make mobile-variants MODEL=... IMAGE=... [CALIBRATION=dir] [SET=name]` running `PYTHONPATH=$(PY_DIR)/src $(PY) scripts/mobile_variants.py ...`.

- [ ] **Step 1:** Implement (reuse `calibration_images` logic from `prepare_browser_bench.py` by importing it, not copying).
- [ ] **Step 2: Verify** on the real famacha models:
  `make mobile-variants MODEL=/home/mauriciobenjamin700/projects/companies/iagro/famacha/classify.onnx IMAGE=<an image from famachapp-models/images> SET=famacha-classify`
  Expected: 8 model files + 4 configs + `report.json` in `bench/mobile/famacha-classify/`; table printed; `git status` shows nothing under `bench/mobile/`. Repeat with `detect.onnx`, `SET=famacha-detect`.
- [ ] **Step 3:** Commit `feat: add mobile-variants target for on-device comparison`.

---

### Task 6: Docs, README, CHANGELOG

**Files:**
- Create: `docs/guia/mobile.md`, `docs/guia/mobile.en.md`
- Modify: `mkdocs.yml` (nav after "Meia precisão": `- Mobile nativo (.ort): guia/mobile.md`, plus EN nav translation if the i18n config lists one).

- [ ] **Step 1:** Write the guide, FastAPI-tutorial style: when `.ort` helps (ORT Mobile, reduced builds, start-up), `fixed` vs `runtime`, `export_ort` → `benchmark_model` → `make mobile-variants`, carrying files to the device, the runtime ≥ converter version rule, and `!!! warning` that desktop numbers don't decide the mobile question. Complete runnable examples; recap at the end. Mirror in EN.
- [ ] **Step 2:** `~/.pyenv/versions/3.13.4/bin/mkdocs build --strict` → 0 warnings; confirm every new cross-page anchor exists in `site/guia/mobile/index.html` (strict mode only reports broken anchors as INFO).
- [ ] **Step 3:** Commit `docs: guide for .ort export and variant benchmark`.
