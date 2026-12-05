import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

import { afterEach, describe, expect, it, vi } from "vitest";

/**
 * Tests for how the SDK reaches `onnxruntime-web`.
 *
 * A static import of the runtime puts ~90 kB brotli of ONNX Runtime into every
 * chunk that reaches the package, so an app importing a task class from its boot
 * path pays for the runtime before its first paint. The SDK loads it on the first
 * session creation instead; these tests pin both halves: no source file imports
 * the runtime by value, and the loader caches, retries after a failure, and
 * guards synchronous access.
 */

const SRC = join(import.meta.dirname, "..", "src");

/** Every `.ts` file under `dir`, recursively. */
function sources(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) return sources(full);
    return entry.name.endsWith(".ts") ? [full] : [];
  });
}

class FakeTensor {
  constructor(
    public readonly type: string,
    public readonly data: Float32Array,
    public readonly dims: number[],
  ) {}
}

afterEach(() => {
  vi.doUnmock("onnxruntime-web");
  vi.resetModules();
});

describe("onnxruntime-web is never imported statically", () => {
  it("no source file imports it by value", () => {
    const offenders = sources(SRC).filter((file) =>
      /^import\s+(?!type\b)[^;]*from\s+"onnxruntime-web"/m.test(readFileSync(file, "utf8")),
    );
    expect(offenders).toEqual([]);
  });

  it("the only dynamic import lives in the runtime loader", () => {
    const importers = sources(SRC)
      .filter((file) => readFileSync(file, "utf8").includes('import("onnxruntime-web")'))
      .map((file) => file.slice(SRC.length + 1));
    expect(importers).toEqual(["core/runtime.ts"]);
  });
});

describe("loadOrtRuntime", () => {
  it("refuses synchronous access before anything loaded the runtime", async () => {
    vi.doMock("onnxruntime-web", () => ({ Tensor: FakeTensor }));
    const { ortRuntime } = await import("../src/core/runtime.js");
    expect(() => ortRuntime()).toThrow(/await loadOrtRuntime\(\)/);
  });

  it("loads once and serves the same namespace afterwards", async () => {
    vi.doMock("onnxruntime-web", () => ({ Tensor: FakeTensor }));
    const { loadOrtRuntime, ortRuntime } = await import("../src/core/runtime.js");
    const [first, second] = await Promise.all([loadOrtRuntime(), loadOrtRuntime()]);
    expect(first).toBe(second);
    expect(ortRuntime()).toBe(first);
    expect(await loadOrtRuntime()).toBe(first);
  });

  it("lets toFloat32Tensor run once the runtime is loaded", async () => {
    vi.doMock("onnxruntime-web", () => ({ Tensor: FakeTensor }));
    const { loadOrtRuntime } = await import("../src/core/runtime.js");
    const { toFloat32Tensor } = await import("../src/preprocess/image.js");
    expect(() => toFloat32Tensor(new Float32Array(4), [1, 4])).toThrow(/not loaded yet/);
    await loadOrtRuntime();
    const tensor = toFloat32Tensor(new Float32Array(4), [1, 4]);
    expect(tensor).toBeInstanceOf(FakeTensor);
    expect(tensor.dims).toEqual([1, 4]);
  });

  it("does not cache a failed import", async () => {
    let calls = 0;
    vi.doMock("onnxruntime-web", () => {
      calls += 1;
      if (calls === 1) throw new Error("chunk failed to load");
      return { Tensor: FakeTensor };
    });
    const { loadOrtRuntime } = await import("../src/core/runtime.js");
    await expect(loadOrtRuntime()).rejects.toThrow();
    await expect(loadOrtRuntime()).resolves.toHaveProperty("Tensor", FakeTensor);
  });
});
