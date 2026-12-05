/**
 * Lazy access to the `onnxruntime-web` module.
 *
 * The SDK never imports `onnxruntime-web` statically. A static import makes the
 * runtime (about 90 kB brotli of JavaScript, before any `.wasm`) part of every
 * chunk that reaches this package, so an app that imports a `Classifier` from a
 * module on its boot path, or through a barrel that re-exports one, downloads and
 * parses ONNX Runtime before its first paint even when no model ever runs.
 * Measured on a production PWA: 101.6 kB brotli of the 283.6 kB its `index.html`
 * loaded was the runtime chunk, pulled in by a services barrel.
 *
 * The module is fetched on the first {@link loadOrtRuntime} call, which every
 * session creation awaits, and cached for the life of the page.
 */

import type * as ort from "onnxruntime-web";

import { OrtVisionError } from "./exceptions.js";

/** The `onnxruntime-web` namespace, as its type declarations describe it. */
export type OrtRuntime = typeof ort;

let runtime: OrtRuntime | undefined;
let pending: Promise<OrtRuntime> | undefined;

/**
 * Load `onnxruntime-web` once and return its namespace.
 *
 * {@link OrtSession.create} awaits this, so code that only goes through the
 * tasks never calls it. Call it yourself before using a helper that builds a
 * tensor ({@link toFloat32Tensor}) without having created a session, or early in
 * the page to start the download while the user is still on another screen.
 *
 * A failed import is not cached: the next call tries again.
 *
 * @returns The `onnxruntime-web` module namespace.
 */
export function loadOrtRuntime(): Promise<OrtRuntime> {
  if (runtime !== undefined) return Promise.resolve(runtime);
  pending ??= import("onnxruntime-web").then(
    (mod) => {
      runtime = mod as OrtRuntime;
      return runtime;
    },
    (error: unknown) => {
      pending = undefined;
      throw error;
    },
  );
  return pending;
}

/**
 * The already-loaded `onnxruntime-web` namespace, for synchronous code.
 *
 * Tensors are built synchronously, after a session exists, and every session is
 * created through {@link loadOrtRuntime}; so inside the SDK this never throws.
 *
 * @returns The `onnxruntime-web` module namespace.
 * @throws OrtVisionError When nothing has loaded the runtime yet.
 */
export function ortRuntime(): OrtRuntime {
  if (runtime === undefined) {
    throw new OrtVisionError(
      "onnxruntime-web is not loaded yet: create a session first, or await loadOrtRuntime().",
    );
  }
  return runtime;
}
