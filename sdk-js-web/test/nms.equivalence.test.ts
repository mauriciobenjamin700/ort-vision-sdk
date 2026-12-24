import { describe, expect, it } from "vitest";

import { batchedNms, decodeYoloAnchors, nms } from "../src/postprocess/detection.js";

/**
 * The indexed NMS has to answer exactly what the plain quadratic one answers.
 *
 * `nms` files kept boxes in a grid and can stop at `maxDetections`; both are
 * shortcuts, so neither may change an index. {@link quadraticNms} is the
 * implementation it replaced (0.14.0), kept here as the reference, and every
 * test compares the two over generated inputs, including the ones a grid gets
 * wrong most easily: boxes on cell borders, ties, degenerate, inverted and
 * non-finite boxes.
 */
function quadraticNms(
  boxes: Float32Array,
  scores: Float32Array,
  iouThreshold: number,
): Int32Array {
  const n = scores.length;
  const order = Array.from({ length: n }, (_, i) => i);
  order.sort((a, b) => scores[b]! - scores[a]! || a - b);
  const areas = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    areas[i] =
      Math.max(0, boxes[i * 4 + 2]! - boxes[i * 4]!) *
      Math.max(0, boxes[i * 4 + 3]! - boxes[i * 4 + 1]!);
  }
  const suppressed = new Uint8Array(n);
  const keep: number[] = [];
  for (let k = 0; k < n; k++) {
    const a = order[k]!;
    if (suppressed[a]) continue;
    keep.push(a);
    for (let m = k + 1; m < n; m++) {
      const b = order[m]!;
      const iw = Math.max(
        0,
        Math.min(boxes[a * 4 + 2]!, boxes[b * 4 + 2]!) - Math.max(boxes[a * 4]!, boxes[b * 4]!),
      );
      const ih = Math.max(
        0,
        Math.min(boxes[a * 4 + 3]!, boxes[b * 4 + 3]!) -
          Math.max(boxes[a * 4 + 1]!, boxes[b * 4 + 1]!),
      );
      const inter = iw * ih;
      const union = areas[a]! + areas[b]! - inter;
      const iou = union > 0 ? inter / union : 0;
      if (iou > iouThreshold) suppressed[b] = 1;
    }
  }
  return Int32Array.from(keep);
}

/** A seeded uniform generator (mulberry32), so a failure reproduces. */
function rng(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface Candidates {
  readonly boxes: Float32Array;
  readonly scores: Float32Array;
}

/** Boxes scattered over a 640 px frame. */
function spread(n: number, rand: () => number): Candidates {
  const boxes = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    const cx = rand() * 640;
    const cy = rand() * 640;
    const w = 5 + rand() * 120;
    const h = 5 + rand() * 120;
    boxes.set([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], i * 4);
  }
  return { boxes, scores: Float32Array.from({ length: n }, () => 0.25 + rand() * 0.75) };
}

/** Boxes jittered around a few objects, which is what a detector head emits. */
function clustered(n: number, rand: () => number): Candidates {
  const objects = Array.from({ length: 6 }, () => [rand() * 640, rand() * 640, 40 + rand() * 90]);
  const boxes = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    const [cx, cy, side] = objects[Math.floor(rand() * objects.length)] as number[];
    const jitter = (): number => (rand() - 0.5) * 0.4 * side!;
    boxes.set(
      [
        cx! - side! / 2 + jitter(),
        cy! - side! / 2 + jitter(),
        cx! + side! / 2 + jitter(),
        cy! + side! / 2 + jitter(),
      ],
      i * 4,
    );
  }
  return { boxes, scores: Float32Array.from({ length: n }, () => rand()) };
}

/** Integer boxes with few distinct scores: shared edges, exact IoUs and ties. */
function aligned(n: number, rand: () => number): Candidates {
  const boxes = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    const x = Math.floor(rand() * 16) * 10;
    const y = Math.floor(rand() * 16) * 10;
    boxes.set([x, y, x + 10 * Math.floor(rand() * 4), y + 10 * Math.floor(rand() * 4)], i * 4);
  }
  return {
    boxes,
    scores: Float32Array.from({ length: n }, () => Math.floor(rand() * 4) / 4),
  };
}

/** Spread boxes with some coordinates swapped, collapsed or made non-finite. */
function hostile(n: number, rand: () => number): Candidates {
  const { boxes, scores } = spread(n, rand);
  const values = [NaN, Infinity, -Infinity, 0, -0, 1e30, -1e30, 3e38];
  for (let i = 0; i < boxes.length; i++) {
    if (rand() < 0.04) boxes[i] = values[Math.floor(rand() * values.length)] as number;
  }
  return { boxes, scores };
}

const GENERATORS = { spread, clustered, aligned, hostile };
const SIZES = [1, 2, 17, 90, 400, 1500];
const THRESHOLDS = [0, 0.45, 1 / 3, 1, -0.1, NaN];

describe.each(Object.entries(GENERATORS))("nms over %s boxes", (_name, generate) => {
  it.each(SIZES)("answers what the quadratic pass answers for %i candidates", (n) => {
    for (let seed = 1; seed <= 6; seed++) {
      const { boxes, scores } = generate(n, rng(seed));
      for (const threshold of THRESHOLDS) {
        expect(nms(boxes, scores, threshold)).toEqual(quadraticNms(boxes, scores, threshold));
      }
    }
  });

  it("returns a prefix of the full result under maxDetections", () => {
    const { boxes, scores } = generate(400, rng(7));
    for (const threshold of THRESHOLDS) {
      const full = nms(boxes, scores, threshold);
      for (const maxDetections of [0, 1, 5, full.length, full.length + 1]) {
        expect(nms(boxes, scores, threshold, { maxDetections })).toEqual(
          full.slice(0, maxDetections),
        );
      }
    }
  });
});

describe("maxDetections across classes", () => {
  it("returns a prefix of the full batchedNms result", () => {
    for (const generate of Object.values(GENERATORS)) {
      const rand = rng(11);
      const { boxes, scores } = generate(600, rand);
      const classIds = Int32Array.from({ length: 600 }, () => Math.floor(rand() * 5));
      const full = batchedNms(boxes, scores, classIds, 0.45);
      for (const maxDetections of [0, 1, 40, full.length, full.length + 1]) {
        expect(batchedNms(boxes, scores, classIds, 0.45, { maxDetections })).toEqual(
          full.slice(0, maxDetections),
        );
      }
    }
  });

  it.each([1, 4])("caps the decoder without changing what survives (%i classes)", (numClasses) => {
    const rand = rng(13);
    const anchors = 900;
    const output = new Float32Array((4 + numClasses) * anchors);
    for (let a = 0; a < anchors; a++) {
      output[a] = rand() * 640;
      output[anchors + a] = rand() * 640;
      output[2 * anchors + a] = 10 + rand() * 90;
      output[3 * anchors + a] = 10 + rand() * 90;
      for (let c = 0; c < numClasses; c++) output[(4 + c) * anchors + a] = rand();
    }
    const decode = (maxDetections: number): ReturnType<typeof decodeYoloAnchors> =>
      decodeYoloAnchors(output, [1, 4 + numClasses, anchors], {
        numClasses,
        originalWidth: 640,
        originalHeight: 640,
        padLeft: 0,
        padTop: 0,
        scale: 1,
        confThreshold: 0.25,
        iouThreshold: 0.45,
        maxDetections,
      });
    const full = decode(anchors);
    const capped = decode(50);

    expect(full.classIds.length).toBeGreaterThan(50);
    expect(capped.anchorIndices).toEqual(full.anchorIndices.slice(0, 50));
    expect(capped.boxesXyxy).toEqual(full.boxesXyxy.slice(0, 200));
    expect(capped.classIds).toEqual(full.classIds.slice(0, 50));
    expect(capped.confidences).toEqual(full.confidences.slice(0, 50));
    expect(decode(0).anchorIndices).toHaveLength(0);
  });
});
