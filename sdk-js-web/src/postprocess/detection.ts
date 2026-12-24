/**
 * Detection head postprocessing: anchor-free YOLO decoding + non-maximum suppression.
 *
 * The shared {@link decodeYoloAnchors} helper does the per-anchor work that
 * is identical for plain detection and segmentation (transpose, xywh→xyxy,
 * letterbox unmap, per-class NMS, sort & cap). {@link decodeYolo} is a thin
 * wrapper around it; the segmentation module ({@link ./segmentation.js})
 * calls the helper directly so it can also recover the per-anchor mask
 * coefficients.
 *
 * Works for any YOLO export with the post-v8 anchor-free head:
 * **YOLOv8 / v9 / v10 / v11 / v12** detect heads, all of which share the
 * `[1, 4 + nc, N]` output layout.
 */

import { InferenceError } from "../core/exceptions.js";
import { BoundingBox } from "../types.js";

/**
 * Largest side, in cells, of the grid {@link nms} files kept boxes into.
 *
 * Past it the empty cells cost more to build and walk than they save: on 2000
 * spread boxes a side of 32 ran slower than 16.
 */
const MAX_GRID_SIDE = 16;

/**
 * The boxes {@link nms} has kept so far, filed by the grid cells they touch.
 *
 * Two boxes that overlap share at least one cell, because the column and row of
 * a coordinate never decrease as the coordinate grows. So a candidate only has
 * to be compared with the kept boxes filed in its own cells, and every box it
 * could overlap is among them. A box touching several cells is filed in each.
 *
 * The side grows with the number of candidates, down to a single cell for a
 * handful of boxes, where a grid would be pure overhead. Coordinates that do not
 * map to a cell (`NaN`, or an infinite extent) fall into the first one, and an
 * inverted box touches none: neither overlaps anything, so nothing is missed.
 */
class KeptBoxes {
  private readonly _side: number;
  private readonly _minX: number;
  private readonly _minY: number;
  private readonly _cellsPerX: number;
  private readonly _cellsPerY: number;
  private readonly _cells: number[][] = [];
  private readonly _boxes: Float32Array;
  private readonly _areas: Float32Array;
  private _count = 0;

  /** @param boxes Every candidate, flat xyxy; sets the grid's extent. */
  constructor(boxes: Float32Array) {
    const n = boxes.length / 4;
    this._side = Math.min(MAX_GRID_SIDE, Math.max(1, Math.ceil(Math.sqrt(n) / 4)));
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < boxes.length; i += 4) {
      const x1 = boxes[i] as number;
      const y1 = boxes[i + 1] as number;
      const x2 = boxes[i + 2] as number;
      const y2 = boxes[i + 3] as number;
      if (x1 < minX) minX = x1;
      if (y1 < minY) minY = y1;
      if (x2 > maxX) maxX = x2;
      if (y2 > maxY) maxY = y2;
    }
    this._minX = minX;
    this._minY = minY;
    this._cellsPerX = this._side / (maxX - minX);
    this._cellsPerY = this._side / (maxY - minY);
    for (let i = 0; i < this._side * this._side; i++) this._cells.push([]);
    this._boxes = new Float32Array(boxes.length);
    this._areas = new Float32Array(n);
  }

  /**
   * File the box unless one already kept overlaps it beyond `iouThreshold`.
   *
   * @returns Whether the box was kept.
   */
  tryKeep(x1: number, y1: number, x2: number, y2: number, iouThreshold: number): boolean {
    const side = this._side;
    const last = side - 1;
    const firstColumn = Math.min(last, (x1 - this._minX) * this._cellsPerX) | 0;
    const lastColumn = Math.min(last, (x2 - this._minX) * this._cellsPerX) | 0;
    const firstRow = Math.min(last, (y1 - this._minY) * this._cellsPerY) | 0;
    const lastRow = Math.min(last, (y2 - this._minY) * this._cellsPerY) | 0;
    const boxes = this._boxes;
    const areas = this._areas;
    const area = Math.fround(Math.max(0, x2 - x1) * Math.max(0, y2 - y1));

    for (let row = firstRow; row <= lastRow; row++) {
      for (let column = firstColumn; column <= lastColumn; column++) {
        const cell = this._cells[row * side + column] as number[];
        for (let c = 0; c < cell.length; c++) {
          const k = cell[c] as number;
          const at = k * 4;
          const iw =
            Math.min(boxes[at + 2] as number, x2) - Math.max(boxes[at] as number, x1);
          if (!(iw > 0)) continue;
          const ih =
            Math.min(boxes[at + 3] as number, y2) - Math.max(boxes[at + 1] as number, y1);
          if (!(ih > 0)) continue;
          const inter = iw * ih;
          const union = (areas[k] as number) + area - inter;
          if (union > 0 && inter / union > iouThreshold) return false;
        }
      }
    }

    const k = this._count++;
    boxes[k * 4] = x1;
    boxes[k * 4 + 1] = y1;
    boxes[k * 4 + 2] = x2;
    boxes[k * 4 + 3] = y2;
    areas[k] = area;
    for (let row = firstRow; row <= lastRow; row++) {
      for (let column = firstColumn; column <= lastColumn; column++) {
        (this._cells[row * side + column] as number[]).push(k);
      }
    }
    return true;
  }
}

/**
 * Greedy non-maximum suppression on axis-aligned bounding boxes.
 *
 * Mirrors `torchvision.ops.nms` (keeps boxes with the highest score, drops
 * any subsequent box whose IoU exceeds the threshold).
 *
 * @param boxes Flat array of length `4 * N` in xyxy order: `[x1,y1,x2,y2, ...]`.
 * @param scores Detection score per box, length `N`.
 * @param iouThreshold Boxes with IoU above this threshold relative to a kept box are suppressed.
 * @param options.maxDetections Stop once this many boxes are kept. The pass is
 *   greedy in score order, so the result is exactly the first `maxDetections`
 *   entries of the unlimited one. Defaults to no limit.
 * @returns Indices of kept boxes, in descending score order. Boxes tied on
 *   score are visited lowest-index first, so the survivor of a tie is
 *   deterministic and matches both `torchvision` and the Python SDK.
 *
 * Each candidate is compared with the kept boxes near it ({@link KeptBoxes})
 * instead of each kept box with every candidate left. That is the same set of
 * decisions: a candidate falls exactly when some kept box ahead of it overlaps
 * it beyond the threshold. An IoU is never negative, so a negative threshold
 * suppresses everything after the first box, which is answered directly.
 */
export function nms(
  boxes: Float32Array,
  scores: Float32Array,
  iouThreshold: number,
  options: { readonly maxDetections?: number } = {},
): Int32Array {
  const n = scores.length;
  const limit = options.maxDetections ?? Infinity;
  if (n === 0 || limit <= 0) return new Int32Array(0);

  const order = new Array<number>(n);
  for (let i = 0; i < n; i++) order[i] = i;
  order.sort((a, b) => (scores[b] as number) - (scores[a] as number) || a - b);
  if (iouThreshold < 0) return Int32Array.of(order[0] as number);

  const kept = new KeptBoxes(boxes);
  const keep: number[] = [];
  for (let k = 0; k < n && keep.length < limit; k++) {
    const candidate = order[k] as number;
    const at = candidate * 4;
    const isKept = kept.tryKeep(
      boxes[at] as number,
      boxes[at + 1] as number,
      boxes[at + 2] as number,
      boxes[at + 3] as number,
      iouThreshold,
    );
    if (isKept) keep.push(candidate);
  }
  return Int32Array.from(keep);
}

/**
 * Per-class NMS — boxes are suppressed only by other boxes of the same class.
 *
 * Mirrors `torchvision.ops.batched_nms`.
 *
 * @param boxes Flat array of length `4 * N` in xyxy order.
 * @param scores Detection score per box, length `N`.
 * @param idxs Class index per box, length `N`. Boxes with different `idxs`
 *   never suppress each other.
 * @param iouThreshold IoU threshold for suppression within a class.
 * @param options.maxDetections Return at most this many boxes. No class can
 *   place more than that in the final top, so each per-class pass stops there
 *   too, and the result is exactly the first `maxDetections` entries of the
 *   unlimited one. Defaults to no limit.
 * @returns Indices of kept boxes, sorted by descending score across all
 *   classes. Survivors from different classes that are tied on score are
 *   ordered lowest-index first — an explicit tie-break, because the order the
 *   per-class loop emits them in is an implementation detail (here, `Map`
 *   insertion order; in Python, sorted class order).
 */
export function batchedNms(
  boxes: Float32Array,
  scores: Float32Array,
  idxs: Int32Array,
  iouThreshold: number,
  options: { readonly maxDetections?: number } = {},
): Int32Array {
  if (scores.length === 0) return new Int32Array(0);

  const byClass = new Map<number, number[]>();
  for (let i = 0; i < idxs.length; i++) {
    const c = idxs[i] as number;
    const list = byClass.get(c);
    if (list === undefined) byClass.set(c, [i]);
    else list.push(i);
  }

  const keep: number[] = [];
  for (const indices of byClass.values()) {
    const m = indices.length;
    const subBoxes = new Float32Array(m * 4);
    const subScores = new Float32Array(m);
    for (let k = 0; k < m; k++) {
      const i = indices[k] as number;
      subBoxes[k * 4] = boxes[i * 4] as number;
      subBoxes[k * 4 + 1] = boxes[i * 4 + 1] as number;
      subBoxes[k * 4 + 2] = boxes[i * 4 + 2] as number;
      subBoxes[k * 4 + 3] = boxes[i * 4 + 3] as number;
      subScores[k] = scores[i] as number;
    }
    const subKeep = nms(subBoxes, subScores, iouThreshold, options);
    for (let k = 0; k < subKeep.length; k++) {
      keep.push(indices[subKeep[k] as number] as number);
    }
  }

  keep.sort((a, b) => (scores[b] as number) - (scores[a] as number) || a - b);
  return Int32Array.from(keep.slice(0, options.maxDetections));
}

export interface DecodeYoloAnchorsOptions {
  /** Number of class-score channels following the 4 box channels. */
  readonly numClasses: number;
  readonly originalWidth: number;
  readonly originalHeight: number;
  readonly padLeft: number;
  readonly padTop: number;
  readonly scale: number;
  readonly confThreshold: number;
  readonly iouThreshold: number;
  readonly maxDetections: number;
}

export interface DecodedAnchors {
  /** Indices into the original `numAnchors` axis, in descending confidence order. */
  readonly anchorIndices: Int32Array;
  /** `[k, 4]` boxes in original-image pixel coords, flat row-major xyxy. */
  readonly boxesXyxy: Float32Array;
  /** Predicted class id per survivor. */
  readonly classIds: Int32Array;
  /** Confidence per survivor. */
  readonly confidences: Float32Array;
}

/**
 * Shared YOLO per-anchor decode used by both detection and segmentation
 * (v8 / v9 / v10 / v11 / v12).
 *
 * Only the first `4 + numClasses` channels are read; later channels (e.g.
 * mask coefficients) are ignored — callers can fetch them via the returned
 * {@link DecodedAnchors.anchorIndices}.
 *
 * Candidates are found in two passes, mirroring the Python decoder. The first
 * walks each class row contiguously and only *marks* anchors holding some score
 * at or above the threshold — an anchor's best score clears the threshold
 * exactly when one of its scores does, so no running maximum is needed and the
 * hot loop never writes on a typical frame. The anchor-major scan it replaces
 * read `numClasses` values spaced `numAnchors` apart for every one of the 8400
 * anchors and cost ~1 ms even on a frame with no candidates. The winning class
 * is then picked only for the marked anchors — a few hundred, not 8400 — with
 * the same strict `>` that keeps the lowest class id on a tie.
 *
 * @param data Flat per-anchor output, length `channels * numAnchors`.
 * @param dims Dims as reported by ORT, e.g. `[1, 84, 8400]` (det) or
 *   `[1, 116, 8400]` (seg). The leading batch dim must be 1.
 * @throws {@link InferenceError} when the dims, the class count or the buffer
 *   length do not describe a single-image YOLO output.
 */
export function decodeYoloAnchors(
  data: Float32Array,
  dims: readonly number[],
  options: DecodeYoloAnchorsOptions,
): DecodedAnchors {
  let normalized = dims;
  if (normalized.length === 3) {
    if (normalized[0] !== 1) {
      throw new InferenceError(`decodeYoloAnchors: expected batch size 1, got ${normalized[0]}.`);
    }
    normalized = [normalized[1] as number, normalized[2] as number];
  }
  if (normalized.length !== 2) {
    throw new InferenceError(
      `decodeYoloAnchors: expected 2-D output after batch removal, got dims=${JSON.stringify(dims)}.`,
    );
  }
  const channels = normalized[0] as number;
  const numAnchors = normalized[1] as number;

  const {
    numClasses,
    originalWidth,
    originalHeight,
    padLeft,
    padTop,
    scale,
    confThreshold,
    iouThreshold,
    maxDetections,
  } = options;

  if (numClasses < 1 || numClasses + 4 > channels) {
    throw new InferenceError(
      `decodeYoloAnchors: invalid numClasses=${numClasses} for channels=${channels}.`,
    );
  }
  if (data.length !== channels * numAnchors) {
    throw new InferenceError(
      `decodeYoloAnchors: data length ${data.length} does not match channels*numAnchors=${channels * numAnchors}.`,
    );
  }

  const hit = new Uint8Array(numAnchors);
  const classEnd = (4 + numClasses) * numAnchors;
  for (let row = 4 * numAnchors; row < classEnd; row += numAnchors) {
    for (let a = 0; a < numAnchors; a++) {
      if ((data[row + a] as number) >= confThreshold) hit[a] = 1;
    }
  }

  let count = 0;
  const candidateAnchors = new Int32Array(numAnchors);
  for (let a = 0; a < numAnchors; a++) {
    if (hit[a] === 1) candidateAnchors[count++] = a;
  }
  if (count === 0) return emptyDecoded();

  const flatBoxes = new Float32Array(count * 4);
  const scoresArr = new Float32Array(count);
  const idxsArr = new Int32Array(count);
  for (let i = 0; i < count; i++) {
    const a = candidateAnchors[i] as number;
    const cx = data[a] as number;
    const cy = data[numAnchors + a] as number;
    const w = data[2 * numAnchors + a] as number;
    const h = data[3 * numAnchors + a] as number;
    const x1 = (cx - w / 2 - padLeft) / scale;
    const y1 = (cy - h / 2 - padTop) / scale;
    const x2 = (cx + w / 2 - padLeft) / scale;
    const y2 = (cy + h / 2 - padTop) / scale;
    flatBoxes[i * 4] = Math.max(0, Math.min(originalWidth, x1));
    flatBoxes[i * 4 + 1] = Math.max(0, Math.min(originalHeight, y1));
    flatBoxes[i * 4 + 2] = Math.max(0, Math.min(originalWidth, x2));
    flatBoxes[i * 4 + 3] = Math.max(0, Math.min(originalHeight, y2));
    let bestScore = -Infinity;
    let bestClass = 0;
    for (let c = 0, at = 4 * numAnchors + a; c < numClasses; c++, at += numAnchors) {
      const score = data[at] as number;
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }
    scoresArr[i] = bestScore;
    idxsArr[i] = bestClass;
  }
  const kept = batchedNms(flatBoxes, scoresArr, idxsArr, iouThreshold, { maxDetections });
  const k = kept.length;
  const anchorIndices = new Int32Array(k);
  const boxesXyxy = new Float32Array(k * 4);
  const classIds = new Int32Array(k);
  const confidences = new Float32Array(k);
  for (let i = 0; i < k; i++) {
    const j = kept[i] as number;
    anchorIndices[i] = candidateAnchors[j] as number;
    boxesXyxy[i * 4] = flatBoxes[j * 4] as number;
    boxesXyxy[i * 4 + 1] = flatBoxes[j * 4 + 1] as number;
    boxesXyxy[i * 4 + 2] = flatBoxes[j * 4 + 2] as number;
    boxesXyxy[i * 4 + 3] = flatBoxes[j * 4 + 3] as number;
    classIds[i] = idxsArr[j] as number;
    confidences[i] = scoresArr[j] as number;
  }
  return { anchorIndices, boxesXyxy, classIds, confidences };
}

function emptyDecoded(): DecodedAnchors {
  return {
    anchorIndices: new Int32Array(0),
    boxesXyxy: new Float32Array(0),
    classIds: new Int32Array(0),
    confidences: new Float32Array(0),
  };
}

export interface DecodeYoloOptions {
  readonly originalWidth: number;
  readonly originalHeight: number;
  readonly padLeft: number;
  readonly padTop: number;
  readonly scale: number;
  readonly confThreshold: number;
  readonly iouThreshold: number;
  readonly maxDetections: number;
}

export interface DecodedDetection {
  readonly bbox: BoundingBox;
  readonly classId: number;
  readonly confidence: number;
}

/**
 * Decode an anchor-free YOLO detection output into a list of detections.
 *
 * Works for **YOLOv8 / v9 / v10 / v11 / v12** detect heads.
 *
 * Expected raw shape: `[1, 4 + numClasses, N]`. `numClasses` is inferred
 * from the channel count.
 *
 * @throws {@link InferenceError} when the output is not in that shape.
 */
export function decodeYolo(
  output: Float32Array,
  outputDims: readonly number[],
  options: DecodeYoloOptions,
): DecodedDetection[] {
  const channels = outputDims.length === 3 ? outputDims[1] : outputDims[0];
  if (channels === undefined || channels < 5) {
    throw new InferenceError(
      `decodeYolo: invalid output channel count ${channels} (expected >= 5).`,
    );
  }
  const numClasses = channels - 4;

  const decoded = decodeYoloAnchors(output, outputDims, {
    numClasses,
    ...options,
  });

  const results: DecodedDetection[] = [];
  for (let i = 0; i < decoded.classIds.length; i++) {
    results.push({
      bbox: new BoundingBox(
        decoded.boxesXyxy[i * 4] as number,
        decoded.boxesXyxy[i * 4 + 1] as number,
        decoded.boxesXyxy[i * 4 + 2] as number,
        decoded.boxesXyxy[i * 4 + 3] as number,
      ),
      classId: decoded.classIds[i] as number,
      confidence: decoded.confidences[i] as number,
    });
  }
  return results;
}
