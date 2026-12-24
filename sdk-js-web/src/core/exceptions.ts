/**
 * Exceptions raised by the SDK.
 *
 * All exceptions inherit from {@link OrtVisionError}, so callers can catch
 * the base class to handle any SDK-originated failure uniformly. One
 * case stays outside: a contradictory option (`normalization` next to `mean`/`std`, or
 * an unknown preset) is a `RangeError`, because it is a programming error, not a
 * vision failure.
 *
 * Every class declares `name` as a **literal** rather than reading it from the
 * constructor. A minifier renames classes, so a derived name reaches a
 * production build as a stray letter and telemetry loses the error type.
 */

/** Base class of every error the SDK raises. */
export class OrtVisionError extends Error {
  override name: string = "OrtVisionError";
}

/**
 * Raised when an ONNX model cannot be loaded into an inference session, or when
 * a task is asked for a model head it does not support.
 */
export class ModelLoadError extends OrtVisionError {
  override name: string = "ModelLoadError";
}

/**
 * Raised when ONNX Runtime fails while executing a model, or when what the model
 * returned is not what the task or decoder can read: a missing output, or a
 * tensor of the wrong shape.
 */
export class InferenceError extends OrtVisionError {
  override name: string = "InferenceError";
}

/** Raised when a requested execution provider is not available. */
export class ProviderNotAvailableError extends OrtVisionError {
  override name: string = "ProviderNotAvailableError";
}

/**
 * Raised when an input image cannot be decoded into the canonical format, or
 * when a preprocessing helper gets a buffer or target size that is not an image.
 */
export class ImageLoadError extends OrtVisionError {
  override name: string = "ImageLoadError";
}

/** Raised when class labels cannot be resolved from the supplied spec. */
export class LabelMapError extends OrtVisionError {
  override name: string = "LabelMapError";
}

/**
 * Raised when a detection task finds nothing and was asked to treat that as an error.
 *
 * Only raised when the caller opts in with `raiseOnEmpty: true`. The default
 * stays an empty result, because "the model looked and found nothing" is a
 * successful inference, not a failure — a photo of an empty field is a valid
 * photo. What the flag is for is the opposite situation: a pipeline step whose
 * *precondition* is that something is there, where an empty result means the
 * caller should stop rather than quietly carry on with zero rows.
 *
 * "Nothing was detected" and "nothing was confident enough" are the same
 * condition here, since the confidence threshold is what decides what counts as
 * a detection in the first place.
 */
export class NoDetectionsError extends OrtVisionError {
  override name: string = "NoDetectionsError";
}

/**
 * Raised when a model cannot be driven as a fused detect→classify pipeline.
 *
 * In the browser this means the file carries no `ovs.*` metadata — it is a
 * plain detector or classifier rather than something `ort_vision_sdk.compose`
 * produced — or the graph is missing an output the pipeline contract requires.
 * Building a pipeline is a Python-side build step; the browser only runs one.
 */
export class FusionError extends OrtVisionError {
  override name: string = "FusionError";
}
