/**
 * Fused letterbox → CHW float32 pipeline with reusable buffers.
 *
 * The composable primitives in {@link ./image.js} each allocate and each walk
 * their input end to end, which is the right shape for a library but the wrong
 * shape for a video loop. Chaining them costs eleven full-buffer passes and six
 * large allocations per frame:
 *
 * `getImageData` → RGBA→RGB → RGB→RGBA → `putImageData` → `drawImage` →
 * `getImageData` → RGBA→RGB → fill → row copies → `toFloat32` → `toCHW`.
 *
 * This module collapses the second half of that into two: one `drawImage` that
 * resizes *and* positions the content inside the padded target in a single
 * accelerated operation, and one loop that reads the resulting RGBA and writes
 * planar float32 directly. The intermediate `RGBImage` at target size, the fill
 * loop, the row copies and the two 4.9 MB `Float32Array` allocations all go
 * away.
 *
 * The primitives stay exactly as they are — they are public API and they are
 * what makes a custom pipeline writable. This is the fast path the built-in
 * tasks take.
 */

import { createCanvas, get2DContext, rgbToImageData, type Canvas2D, type Context2D } from "../core/canvas.js";
import { ImageLoadError } from "../core/exceptions.js";
import { RGBImage } from "../types.js";

const INV_255 = 1 / 255;

/**
 * Context attributes of the target canvas both pipelines resize into.
 *
 * `willReadFrequently: false` keeps the target on the GPU, even though it is
 * read back every frame. The opposite looks right — the attribute exists for
 * canvases read back repeatedly — but it moves the backing store to software,
 * so the downscale from a full-resolution, GPU-backed source runs on the CPU.
 * Measured on the browser bench (`bench/browser`, `breakdown` section: letterbox
 * of a 1080p canvas, then `getImageData`), software against accelerated target,
 * four runs on an Android phone (Mali Bifrost, 320×320): 4–6 ms saved in every
 * run while inference ran on WebGPU (16.4 → 11.3, 17.7 → 11.7, 24.4 → 20.2,
 * 16.7 → 11.1 ms), within noise while it ran on WASM (−4.2 to +2.7 ms), whose
 * threads compete for the same CPU. 2.4 vs 3.0 ms on a desktop RTX. The pixels
 * are the same: `canvasPixelDiff` was 0 on the phone in every run. The resize
 * pipeline does the same draw and read and was not measured separately.
 *
 * Chrome may log "Multiple readback operations using getImageData are faster
 * with the willReadFrequently attribute set to true" for this canvas. On this
 * path the measurement says otherwise.
 */
const TARGET_CONTEXT: CanvasRenderingContext2DSettings = { willReadFrequently: false };

/** One claim on a {@link ReusableBuffer}. */
interface BufferClaim {
  /** The buffer to write into, always `size` long. */
  readonly data: Float32Array;
  /** Whether {@link data} is the held buffer rather than a fresh allocation. */
  readonly reused: boolean;
}

/**
 * A `Float32Array` held across calls, handed out one claim at a time.
 *
 * Both pipelines want the same thing — allocate once, write into it every frame,
 * and fall back to a fresh array when a previous result has not been released
 * yet — so the bookkeeping lives here instead of twice.
 *
 * The part that is not obvious is {@link claim} re-allocating a buffer that is
 * *detached*. `ort.env.wasm.proxy` runs ONNX Runtime in a worker and posts the
 * input tensors with their `ArrayBuffer`s in the transfer list, which detaches
 * them on this side. A detached `Float32Array` is silently 0 long: writing to it
 * is a no-op, and the next `InferenceSession.run` rejects with
 * `Tensor's size(N) does not match data length(0)` on every other call — once for
 * the detached buffer, then the throw leaves the claim outstanding so the call
 * after it allocates and succeeds. Treating a buffer that changed length as spent
 * turns that into one extra allocation per transfer, which is what reuse was
 * avoiding, and keeps it correct for any consumer that transfers the tensor
 * rather than copying it.
 */
class ReusableBuffer {
  private readonly _size: number;
  private _buffer: Float32Array;
  private _inUse = false;

  /** @param size Length in floats of every buffer this hands out. */
  constructor(size: number) {
    this._size = size;
    this._buffer = new Float32Array(size);
  }

  /**
   * Take the held buffer, or a fresh one when it is unavailable.
   *
   * Unavailable means either still checked out by an unreleased claim, or
   * detached by whoever it was handed to. The first case allocates for this call
   * only; the second replaces the held buffer, so the allocation is paid once per
   * transfer rather than on every call after it.
   */
  claim(): BufferClaim {
    if (this._inUse) return { data: new Float32Array(this._size), reused: false };
    if (this._buffer.length !== this._size) this._buffer = new Float32Array(this._size);
    this._inUse = true;
    return { data: this._buffer, reused: true };
  }

  /** Mark the held buffer free for the next {@link claim}. */
  release(): void {
    this._inUse = false;
  }
}

/** Geometry of a letterbox, plus the planar tensor data it produced. */
export interface FusedLetterboxResult {
  /** CHW float32 in `[0, 1]`, length `3 * targetHeight * targetWidth`. */
  readonly data: Float32Array;
  /** Factor applied to the original image (`< 1` if downscaled). */
  readonly scale: number;
  /** Horizontal padding in pixels. */
  readonly padLeft: number;
  /** Vertical padding in pixels. */
  readonly padTop: number;
  /**
   * Whether {@link data} is the pipeline's reusable buffer.
   *
   * `true` means the next {@link LetterboxPipeline.run} overwrites it, so a
   * caller keeping the values past its own inference has to copy them.
   */
  readonly reused: boolean;
}

/**
 * Reusable letterbox → tensor pipeline for one target resolution.
 *
 * Holds a target canvas and an output buffer across calls, so a steady stream
 * of frames at the same size allocates nothing. Create one per task, not per
 * frame.
 */
export class LetterboxPipeline {
  private readonly _targetWidth: number;
  private readonly _targetHeight: number;
  private readonly _fill: readonly [number, number, number];
  private readonly _target: Canvas2D;
  private readonly _targetContext: Context2D;
  private readonly _buffer: ReusableBuffer;
  private _source: Canvas2D | null = null;
  private _sourceContext: Context2D | null = null;

  /**
   * @param targetWidth Model input width in pixels.
   * @param targetHeight Model input height in pixels.
   * @param fill RGB padding colour; defaults to YOLO grey.
   * @throws {@link ImageLoadError} when either target side is not positive.
   */
  constructor(
    targetWidth: number,
    targetHeight: number,
    fill: readonly [number, number, number] = [114, 114, 114],
  ) {
    if (targetWidth <= 0 || targetHeight <= 0) {
      throw new ImageLoadError(`Invalid letterbox target ${targetWidth}x${targetHeight}.`);
    }
    this._targetWidth = targetWidth;
    this._targetHeight = targetHeight;
    this._fill = fill;
    this._target = createCanvas(targetWidth, targetHeight);
    this._targetContext = get2DContext(this._target, TARGET_CONTEXT);
    this._targetContext.imageSmoothingEnabled = true;
    this._targetContext.imageSmoothingQuality = "high";
    this._buffer = new ReusableBuffer(3 * targetHeight * targetWidth);
  }

  /** The `[width, height]` this pipeline letterboxes into. */
  get targetSize(): readonly [number, number] {
    return [this._targetWidth, this._targetHeight];
  }

  /**
   * Letterbox an image and write it as planar float32.
   *
   * The returned buffer is reused between calls unless a previous result is
   * still checked out — {@link release} marks it free again. A second `run`
   * before the first is released allocates a fresh buffer rather than
   * corrupting it, so concurrent `predict()` calls on one task stay correct at
   * the cost of the allocation they were trying to avoid. A buffer that was
   * detached by a consumer that transferred it is replaced rather than written
   * into — see {@link ReusableBuffer}.
   *
   * @param image Source image in the SDK's canonical HWC RGB layout.
   * @param canvas Optional drawable already holding exactly `image`'s pixels at
   *   `image.width × image.height`, fully opaque. When given it is drawn
   *   straight into the target, skipping the RGB→RGBA rebuild and the
   *   `putImageData` onto the scratch canvas — two full-resolution passes per
   *   frame. The tasks pass the canvas `loadImage` decoded onto; a caller with a
   *   translucent source must not, since the result would composite its alpha.
   */
  run(image: RGBImage, canvas: CanvasImageSource | null = null): FusedLetterboxResult {
    const targetWidth = this._targetWidth;
    const targetHeight = this._targetHeight;
    const scale = Math.min(targetWidth / image.width, targetHeight / image.height);
    const scaledWidth = Math.round(image.width * scale);
    const scaledHeight = Math.round(image.height * scale);
    const padLeft = Math.floor((targetWidth - scaledWidth) / 2);
    const padTop = Math.floor((targetHeight - scaledHeight) / 2);

    const drawable = canvas ?? this._paintSource(image);

    const context = this._targetContext;
    if (padLeft > 0 || padTop > 0 || scaledWidth !== targetWidth || scaledHeight !== targetHeight) {
      context.fillStyle = `rgb(${this._fill[0]},${this._fill[1]},${this._fill[2]})`;
      context.fillRect(0, 0, targetWidth, targetHeight);
    }
    context.drawImage(
      drawable,
      0,
      0,
      image.width,
      image.height,
      padLeft,
      padTop,
      scaledWidth,
      scaledHeight,
    );

    const rgba = context.getImageData(0, 0, targetWidth, targetHeight).data;
    const { data, reused } = this._buffer.claim();

    const plane = targetWidth * targetHeight;
    for (let pixel = 0, offset = 0; pixel < plane; pixel++, offset += 4) {
      data[pixel] = (rgba[offset] as number) * INV_255;
      data[plane + pixel] = (rgba[offset + 1] as number) * INV_255;
      data[2 * plane + pixel] = (rgba[offset + 2] as number) * INV_255;
    }

    return { data, scale, padLeft, padTop, reused };
  }

  /**
   * Mark the reusable buffer free again.
   *
   * Call it once the tensor built from a {@link run} result has been handed to
   * ONNX Runtime and the run has resolved — after that the values are inside
   * the WASM heap and the buffer can be overwritten.
   *
   * Pass the result being released when several runs can be outstanding at
   * once. A result that got a fresh allocation (`reused: false`) holds nothing
   * of the pipeline's, so releasing it is a no-op; without that check, the
   * caller finishing with a fresh buffer would free the shared one while
   * another caller still had its frame in it. Called without an argument it
   * frees the shared buffer unconditionally, as before.
   *
   * @param result The {@link run} result being released.
   */
  release(result?: { readonly reused: boolean }): void {
    if (result !== undefined && !result.reused) return;
    this._buffer.release();
  }

  /**
   * Paint an image onto the scratch source canvas and return that canvas.
   *
   * The canvas is only reallocated when a frame arrives at a different size
   * than the last one, which for a camera or video source is never after the
   * first.
   *
   * @param image Source image in the SDK's canonical HWC RGB layout.
   */
  private _paintSource(image: RGBImage): CanvasImageSource {
    const { width, height } = image;
    if (this._source === null || this._source.width !== width || this._source.height !== height) {
      this._source = createCanvas(width, height);
      this._sourceContext = get2DContext(this._source);
    }
    (this._sourceContext as Context2D).putImageData(rgbToImageData(image), 0, 0);
    return this._source as CanvasImageSource;
  }
}

/**
 * Write an RGBA buffer as normalized planar float32.
 *
 * Shared by {@link ResizePipeline} and exported for a custom pipeline that
 * already holds pixels and wants the SDK's exact arithmetic.
 *
 * The expression is `(value / 255 - mean) / std`, evaluated in that order on
 * purpose: folding it into a single multiply-add (`value * k + b`) computes the
 * same quantity but rounds differently, and the tasks' output is asserted to be
 * bit-identical to the composable `normalize` → `toCHW` path.
 *
 * @param rgba Source pixels, 4 bytes per pixel, `width * height` long.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param mean Per-channel RGB mean, already in `[0, 1]`.
 * @param std Per-channel RGB standard deviation.
 * @param out Destination buffer, `3 * width * height` long.
 * @param stride Bytes per source pixel: 4 for canvas RGBA, 3 for packed RGB.
 */
export function writePlanarFloat32(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  mean: readonly [number, number, number],
  std: readonly [number, number, number],
  out: Float32Array,
  stride: number = 4,
): void {
  const plane = width * height;
  const m0 = mean[0];
  const m1 = mean[1];
  const m2 = mean[2];
  const s0 = std[0];
  const s1 = std[1];
  const s2 = std[2];
  for (let pixel = 0, offset = 0; pixel < plane; pixel++, offset += stride) {
    out[pixel] = ((rgba[offset] as number) * INV_255 - m0) / s0;
    out[plane + pixel] = ((rgba[offset + 1] as number) * INV_255 - m1) / s1;
    out[2 * plane + pixel] = ((rgba[offset + 2] as number) * INV_255 - m2) / s2;
  }
}

/** Planar tensor data produced by {@link ResizePipeline}. */
export interface FusedResizeResult {
  /** CHW float32, normalized, length `3 * targetHeight * targetWidth`. */
  readonly data: Float32Array;
  /**
   * Whether {@link data} is the pipeline's reusable buffer.
   *
   * `true` means the next {@link ResizePipeline.run} overwrites it, so a caller
   * keeping the values past its own inference has to copy them.
   */
  readonly reused: boolean;
}

/**
 * Reusable stretch-resize → normalized tensor pipeline for one target size.
 *
 * The classification counterpart of {@link LetterboxPipeline}. A classifier
 * stretches to the model's square input instead of letterboxing into it — no
 * padding, no scale to invert later, because nothing is mapped back onto the
 * source image afterwards. That difference is why it cannot simply reuse the
 * letterbox path.
 *
 * What it does share is the technique. The composable route
 * (`resize` → `normalize` → `toCHW`) allocates an `RGBImage` and two
 * `Float32Array`s and walks each end to end on every call: about 1.4 MB of
 * fresh garbage per 224×224 `predict()`, produced at the exact moment a phone
 * near its memory ceiling can least afford it. Here one `drawImage` resizes,
 * and one loop reads the resulting RGBA and writes normalized planar float32
 * into a buffer held across calls.
 *
 * Create one per task, not per frame.
 */
export class ResizePipeline {
  private readonly _targetWidth: number;
  private readonly _targetHeight: number;
  private readonly _mean: readonly [number, number, number];
  private readonly _std: readonly [number, number, number];
  private readonly _buffer: ReusableBuffer;
  private _target: Canvas2D | null = null;
  private _targetContext: Context2D | null = null;
  private _source: Canvas2D | null = null;
  private _sourceContext: Context2D | null = null;

  /**
   * @param targetWidth Model input width in pixels.
   * @param targetHeight Model input height in pixels.
   * @param mean Per-channel RGB mean in `[0, 1]`. Defaults to no shift.
   * @param std Per-channel RGB standard deviation. Defaults to no scaling.
   * @throws {@link ImageLoadError} when either target side is not positive.
   */
  constructor(
    targetWidth: number,
    targetHeight: number,
    mean: readonly [number, number, number] = [0, 0, 0],
    std: readonly [number, number, number] = [1, 1, 1],
  ) {
    if (targetWidth <= 0 || targetHeight <= 0) {
      throw new ImageLoadError(`Invalid resize target ${targetWidth}x${targetHeight}.`);
    }
    this._targetWidth = targetWidth;
    this._targetHeight = targetHeight;
    this._mean = mean;
    this._std = std;
    this._buffer = new ReusableBuffer(3 * targetHeight * targetWidth);
  }

  /** The `[width, height]` this pipeline resizes into. */
  get targetSize(): readonly [number, number] {
    return [this._targetWidth, this._targetHeight];
  }

  /**
   * Resize an image to the target size and write it as normalized planar float32.
   *
   * An image that already arrives at the target size skips the canvas entirely
   * and is read straight out of its packed RGB — which is both faster and what
   * keeps the result identical to `resize()`, whose own fast path returns the
   * input untouched.
   *
   * Buffer reuse follows {@link ReusableBuffer}: held across calls, replaced when
   * a consumer detached it by transferring the tensor.
   *
   * @param image Source image in the SDK's canonical HWC RGB layout.
   * @param canvas Optional opaque drawable holding exactly `image`'s pixels —
   *   see {@link LetterboxPipeline.run}. Ignored on the same-size fast path,
   *   which never touches a canvas.
   */
  run(image: RGBImage, canvas: CanvasImageSource | null = null): FusedResizeResult {
    const targetWidth = this._targetWidth;
    const targetHeight = this._targetHeight;
    const { data, reused } = this._buffer.claim();

    if (image.width === targetWidth && image.height === targetHeight) {
      writePlanarFloat32(image.data, targetWidth, targetHeight, this._mean, this._std, data, 3);
      return { data, reused };
    }

    const drawable = canvas ?? this._paintSource(image);
    const context = this._ensureTarget();
    context.drawImage(drawable, 0, 0, image.width, image.height, 0, 0, targetWidth, targetHeight);

    const rgba = context.getImageData(0, 0, targetWidth, targetHeight).data;
    writePlanarFloat32(rgba, targetWidth, targetHeight, this._mean, this._std, data);
    return { data, reused };
  }

  /**
   * Mark the reusable buffer free again.
   *
   * Call it once the tensor built from a {@link run} result has been handed to
   * ONNX Runtime and the run has resolved — after that the values are inside
   * the WASM heap and the buffer can be overwritten.
   *
   * Pass the result being released when several runs can be outstanding at
   * once. A result that got a fresh allocation (`reused: false`) holds nothing
   * of the pipeline's, so releasing it is a no-op; without that check, the
   * caller finishing with a fresh buffer would free the shared one while
   * another caller still had its frame in it. Called without an argument it
   * frees the shared buffer unconditionally, as before.
   *
   * @param result The {@link run} result being released.
   */
  release(result?: { readonly reused: boolean }): void {
    if (result !== undefined && !result.reused) return;
    this._buffer.release();
  }

  /**
   * Build the target canvas on first use.
   *
   * Lazily, so a pipeline constructed where no canvas implementation exists
   * (a Node test, a worker without OffscreenCanvas) only fails if it is asked
   * to resize something.
   */
  private _ensureTarget(): Context2D {
    if (this._target === null) {
      this._target = createCanvas(this._targetWidth, this._targetHeight);
      this._targetContext = get2DContext(this._target, TARGET_CONTEXT);
      this._targetContext.imageSmoothingEnabled = true;
      this._targetContext.imageSmoothingQuality = "high";
    }
    return this._targetContext as Context2D;
  }

  /**
   * Paint an image onto the scratch source canvas and return that canvas.
   *
   * @param image Source image in the SDK's canonical HWC RGB layout.
   */
  private _paintSource(image: RGBImage): CanvasImageSource {
    const { width, height } = image;
    if (this._source === null || this._source.width !== width || this._source.height !== height) {
      this._source = createCanvas(width, height);
      this._sourceContext = get2DContext(this._source);
    }
    (this._sourceContext as Context2D).putImageData(rgbToImageData(image), 0, 0);
    return this._source as CanvasImageSource;
  }
}

/**
 * Resize an image into normalized planar float32 without keeping any state.
 *
 * The allocation-free path is {@link ResizePipeline}; this is the one-shot
 * form, for a caller who wants the fused behaviour without owning a pipeline.
 *
 * @param image Source image in the SDK's canonical HWC RGB layout.
 * @param targetWidth Model input width in pixels.
 * @param targetHeight Model input height in pixels.
 * @param mean Per-channel RGB mean in `[0, 1]`. Defaults to no shift.
 * @param std Per-channel RGB standard deviation. Defaults to no scaling.
 */
export function resizeToTensorData(
  image: RGBImage,
  targetWidth: number,
  targetHeight: number,
  mean: readonly [number, number, number] = [0, 0, 0],
  std: readonly [number, number, number] = [1, 1, 1],
): FusedResizeResult {
  return new ResizePipeline(targetWidth, targetHeight, mean, std).run(image);
}

/**
 * Build a zero-filled CHW tensor payload for a warm-up run.
 *
 * @param width Model input width in pixels.
 * @param height Model input height in pixels.
 */
export function zeroTensorData(width: number, height: number): Float32Array {
  return new Float32Array(3 * height * width);
}

/**
 * Letterbox an image into planar float32 without keeping any state.
 *
 * The allocation-free path is {@link LetterboxPipeline}; this is the one-shot
 * form, for a caller who wants the fused behaviour without owning a pipeline.
 *
 * @param image Source image in the SDK's canonical HWC RGB layout.
 * @param targetWidth Model input width in pixels.
 * @param targetHeight Model input height in pixels.
 * @param fill RGB padding colour; defaults to YOLO grey.
 */
export function letterboxToTensorData(
  image: RGBImage,
  targetWidth: number,
  targetHeight: number,
  fill: readonly [number, number, number] = [114, 114, 114],
): FusedLetterboxResult {
  return new LetterboxPipeline(targetWidth, targetHeight, fill).run(image);
}
