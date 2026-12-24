"""Exceptions raised by the SDK.

All exceptions inherit from :class:`OrtVisionError`, so callers can catch the
base class to handle any SDK-originated failure uniformly.

The one case outside it is a contradictory argument (``normalization`` next to
``mean``/``std``, or an unknown preset), which stays a plain :class:`ValueError`:
that is a programming error, not a vision failure.

:class:`UnsupportedHeadError`, :class:`ModelOutputError` and
:class:`ImageShapeError` are internal: catch their public parent. They exist
because those failures used to be a bare :class:`ValueError`, and inheriting from
both keeps an ``except ValueError`` written against it working.
"""

from __future__ import annotations


class OrtVisionError(Exception):
    """Base class for all ort-vision-sdk errors."""


class ModelLoadError(OrtVisionError):
    """Raised when an ONNX model cannot be loaded into an inference session.

    Also raised when a task is asked for a model head it does not support.
    """


class InferenceError(OrtVisionError):
    """Raised when ONNX Runtime fails while executing a model.

    Also raised when what the model returned is not what the task or decoder can
    read, such as a tensor of the wrong shape.
    """


class ProviderNotAvailableError(OrtVisionError):
    """Raised when a requested execution provider is not available in this ORT build."""


class ImageLoadError(OrtVisionError):
    """Raised when an input image cannot be decoded into the canonical array format.

    Also raised when a preprocessing helper gets an array that is not an image.
    """


class LabelMapError(OrtVisionError):
    """Raised when class labels cannot be resolved from the supplied spec."""


class NoDetectionsError(OrtVisionError):
    """Raised when a detection task finds nothing and was asked to treat that as an error.

    Only raised when the caller opts in with ``raise_on_empty=True``. The
    default stays an empty result, because "the model looked and found nothing"
    is a successful inference, not a failure — a photo of an empty field is a
    valid photo. What the flag is for is the opposite situation: a pipeline step
    whose *precondition* is that something is there, where an empty result means
    the caller should stop rather than quietly carry on with zero rows.

    "Nothing was detected" and "nothing was confident enough" are the same
    condition here, since the confidence threshold is what decides what counts
    as a detection in the first place. Raise the threshold and the error covers
    the stricter bar.
    """


class FusionError(OrtVisionError):
    """Raised when two models cannot be fused into a single pipeline graph.

    Covers every way :mod:`ort_vision_sdk.compose` can refuse a pair of models:
    an unreadable file, a head layout the bridge cannot decode, opsets that
    cannot be reconciled, a classifier whose graph will not accept a batch of
    crops, or a fused graph that fails its post-build validation run.
    """


class UnsupportedHeadError(ModelLoadError, ValueError):
    """A task was asked for a model head it does not implement."""


class ModelOutputError(InferenceError, ValueError):
    """The model answered with a tensor the task or decoder cannot read."""


class ImageShapeError(ImageLoadError, ValueError):
    """A preprocessing helper got an array whose shape is not an image."""
