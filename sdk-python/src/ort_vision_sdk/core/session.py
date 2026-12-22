"""Thin wrapper around ``onnxruntime.InferenceSession`` with typed metadata."""

from __future__ import annotations

import asyncio
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ort_vision_sdk.core.exceptions import InferenceError, ModelLoadError
from ort_vision_sdk.core.providers import ProviderSpec, provider_name, resolve_providers

if TYPE_CHECKING:
    # onnxruntime is imported lazily at runtime (inside ``OrtSession.__init__``) so
    # the rest of the SDK — preprocessing/postprocessing, types, labels — imports
    # in environments without an onnxruntime wheel (e.g. Pyodide/WASM in a browser,
    # where inference is bridged to onnxruntime-web instead).
    import onnxruntime as ort


def _warn_on_dropped_providers(
    *,
    requested: list[str],
    effective: list[str],
    model_path: Path,
) -> None:
    """Warn when ORT did not register a provider that was asked for by name.

    Only explicit requests are worth a warning. Auto-selection walks a priority
    list precisely so that falling back is the expected outcome, but a caller
    who wrote ``providers=["cuda"]`` and got CPU has a deployment that is ~6x
    slower than intended and no error to point at — the failure surfaces weeks
    later as a latency bill.

    The usual cause is a provider that is compiled into the wheel but cannot
    load: ``onnxruntime-gpu`` always lists ``CUDAExecutionProvider`` as
    available, and it still registers CPU when the loader cannot find
    ``libcudnn``. That makes the outcome depend on things outside this process,
    down to whether ``torch`` (which ships its own cuDNN) was imported first.

    Args:
        requested: Providers passed to ``InferenceSession``, canonical names.
        effective: Providers the session reports having registered.
        model_path: Model the session was built from, named in the message.
    """
    dropped = [provider for provider in requested if provider not in effective]
    if not dropped:
        return
    warnings.warn(
        f"ONNX Runtime did not register the requested execution provider(s) {dropped} for "
        f"{model_path}; the session is running on {effective}. The provider is compiled into "
        "this onnxruntime build but failed to load — for CUDA this is usually a cuDNN the "
        "dynamic loader cannot find. Inference will still produce correct results, on the "
        "fallback provider.",
        UserWarning,
        stacklevel=3,
    )


class _CallbackDelivery:
    """What a ``run_async`` callback hands back to the event loop.

    Attributes:
        outputs: Output arrays delivered by ONNX Runtime.
        error: Error message ONNX Runtime passed, empty or ``None`` on success.
        returned: Set by the callback as its final statement.
    """

    def __init__(self) -> None:
        """Start with nothing delivered."""
        self.outputs: list[np.ndarray] = []
        self.error: str | None = None
        self.returned: bool = False


class OrtSession:
    """Wrap an ONNX Runtime ``InferenceSession`` with convenient metadata access.

    The wrapper exposes input/output names and shapes, manages execution-provider
    selection, and provides a typed :meth:`run` method that operates on
    dictionaries of NumPy arrays.

    Attributes:
        model_path: Filesystem path of the loaded ONNX model.
        providers: Execution providers ONNX Runtime actually registered for this
            session, read back from it after construction. This is the answer to
            "where is this running", and it is not always what was asked for —
            see :attr:`requested_providers`.
        requested_providers: Execution providers that were asked for, after
            alias expansion and auto-selection. Kept separate because ORT can
            silently drop one: ``onnxruntime.get_available_providers()`` reports
            what the wheel was *compiled with*, not what can load, so a CUDA
            build whose cuDNN the loader cannot find registers CPU instead.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        providers: list[ProviderSpec] | None = None,
        session_options: ort.SessionOptions | None = None,
    ) -> None:
        """Load an ONNX model into an ORT inference session.

        Args:
            model_path: Path to the ``.onnx`` model file.
            providers: Execution providers to use, in preference order, as
                names or ``(name, options)`` pairs — see
                :data:`~ort_vision_sdk.core.providers.ProviderSpec`. ``None``
                selects the best available provider automatically.
            session_options: Optional ``SessionOptions`` to customize the session
                (graph optimization level, threading, etc.).

        Raises:
            ModelLoadError: If the model file does not exist or cannot be loaded.
            ProviderNotAvailableError: If a requested provider is not installed.

        Warns:
            UserWarning: If ``providers`` named a provider explicitly and ONNX
                Runtime did not register it, which means the session silently
                fell back — usually to CPU.
        """
        import onnxruntime as ort

        path = Path(model_path)
        if not path.is_file():
            raise ModelLoadError(f"Model file not found: {path}")

        self.model_path: Path = path
        specs = resolve_providers(providers)
        self.requested_providers: list[str] = [provider_name(spec) for spec in specs]

        try:
            self._session: ort.InferenceSession = ort.InferenceSession(
                str(path),
                sess_options=session_options,
                providers=specs,
            )
        except Exception as exc:
            raise ModelLoadError(f"Failed to load ONNX model from {path}: {exc}") from exc

        self.providers: list[str] = list(self._session.get_providers())
        if providers is not None:
            _warn_on_dropped_providers(
                requested=self.requested_providers,
                effective=self.providers,
                model_path=path,
            )

        self._input_names: list[str] = [i.name for i in self._session.get_inputs()]
        self._output_names: list[str] = [o.name for o in self._session.get_outputs()]
        self._input_shapes: list[tuple[int | str, ...]] = [
            tuple(i.shape) for i in self._session.get_inputs()
        ]
        self._output_shapes: list[tuple[int | str, ...]] = [
            tuple(o.shape) for o in self._session.get_outputs()
        ]
        self._input_dtypes: list[str] = [i.type for i in self._session.get_inputs()]

    @property
    def input_names(self) -> list[str]:
        """Names of the model's inputs, in declaration order."""
        return list(self._input_names)

    @property
    def input_name(self) -> str:
        """Name of the first (and usually only) input."""
        return self._input_names[0]

    @property
    def input_dtypes(self) -> list[str]:
        """Declared element types of the inputs, as ONNX Runtime spells them.

        ``"tensor(float)"`` for a normal export, ``"tensor(float16)"`` for one
        exported with ``half=True``. A feed whose dtype does not match makes
        ``run()`` fail with ``Unexpected input data type``, so tasks read this
        and cast at the feed boundary.
        """
        return list(self._input_dtypes)

    @property
    def input_dtype(self) -> str:
        """Declared element type of the first input."""
        return self._input_dtypes[0]

    @property
    def output_names(self) -> list[str]:
        """Names of the model's outputs, in declaration order."""
        return list(self._output_names)

    @property
    def input_shapes(self) -> list[tuple[int | str, ...]]:
        """Declared shapes of the model's inputs (dynamic dims appear as strings)."""
        return [tuple(s) for s in self._input_shapes]

    @property
    def input_shape(self) -> tuple[int | str, ...]:
        """Declared shape of the first input."""
        return tuple(self._input_shapes[0])

    @property
    def output_shapes(self) -> list[tuple[int | str, ...]]:
        """Declared shapes of the model's outputs (dynamic dims appear as strings).

        Exposed so tasks can introspect output metadata (e.g. inferring
        ``num_classes`` from the last static dim) without reaching into the
        backend-specific :attr:`raw` session — which lets an alternative
        :class:`~ort_vision_sdk.core.backend.InferenceBackend` (Pyodide/WASM,
        a native Android bridge) satisfy the same interface.
        """
        return [tuple(s) for s in self._output_shapes]

    @property
    def metadata(self) -> dict[str, str]:
        """Custom metadata the exporter baked into the model.

        For an Ultralytics export this carries ``names`` (the class map),
        ``task``, ``imgsz``, ``stride`` and friends. Exposed so tasks can read
        what the model says about itself — its class names, for instance —
        without reaching into the backend-specific :attr:`raw` session.

        Returns:
            dict[str, str]: The model's custom metadata map. Empty when the
            model carries none.
        """
        return dict(self._session.get_modelmeta().custom_metadata_map)

    @property
    def raw(self) -> ort.InferenceSession:
        """The underlying ``onnxruntime.InferenceSession``, for advanced use cases."""
        return self._session

    def run(
        self,
        feeds: dict[str, np.ndarray],
        *,
        output_names: list[str] | None = None,
    ) -> list[np.ndarray]:
        """Run inference and return the requested outputs.

        Args:
            feeds: Mapping of input name to NumPy array. Keys must match
                :pyattr:`input_names`.
            output_names: Names of the outputs to fetch. ``None`` (default)
                fetches all outputs in declared order.

        Returns:
            A list of NumPy arrays, one per output, in the order requested.

        Raises:
            InferenceError: If ORT raises any error during execution.
        """
        try:
            outputs: list[np.ndarray] = self._session.run(output_names, feeds)
        except Exception as exc:
            raise InferenceError(f"Inference failed: {exc}") from exc
        return outputs

    async def async_run(
        self,
        feeds: dict[str, np.ndarray],
        *,
        output_names: list[str] | None = None,
    ) -> list[np.ndarray]:
        """Async wrapper around :meth:`run` using ``asyncio.to_thread``.

        Off-loads the synchronous ORT call to the asyncio default executor's
        thread pool, so a single inference does not block the event loop.
        This is the right choice for typical async code (FastAPI handlers,
        AnyIO tasks, scripts that intermix I/O and inference): one thread per
        in-flight inference, fully portable across ORT versions.

        For high-throughput concurrency where many awaits should share a
        single thread pool, prefer :meth:`ort_async_run`.

        Args:
            feeds: Mapping of input name to NumPy array.
            output_names: Names of the outputs to fetch. ``None`` (default)
                fetches all outputs in declared order.

        Returns:
            A list of NumPy arrays, one per output, in the order requested.

        Raises:
            InferenceError: If ORT raises any error during execution.
        """
        return await asyncio.to_thread(self.run, feeds, output_names=output_names)

    async def ort_async_run(
        self,
        feeds: dict[str, np.ndarray],
        *,
        output_names: list[str] | None = None,
    ) -> list[np.ndarray]:
        """Async wrapper around ORT's native ``InferenceSession.run_async``.

        Schedules inference on the ONNX Runtime internal thread pool
        (configured via ``intra_op_num_threads`` / ``inter_op_num_threads``
        on your ``SessionOptions``). The returned future resolves when ORT
        invokes its callback on a worker thread; the result is hopped back
        to the event loop via ``loop.call_soon_threadsafe``.

        Use this for **high-concurrency** workloads — dozens or hundreds of
        simultaneous awaits all share the ORT pool, instead of each call
        spawning a Python thread (which is what :meth:`async_run` does). For
        typical one-off async calls, :meth:`async_run` is simpler and equally
        non-blocking.

        Requires ``onnxruntime>=1.16``.

        Args:
            feeds: Mapping of input name to NumPy array.
            output_names: Names of the outputs to fetch. ``None`` (default)
                fetches all outputs in declared order.

        Returns:
            A list of NumPy arrays, one per output.

        Raises:
            InferenceError: If ORT signals an error in the callback, or if
                the installed ORT version does not expose ``run_async``.
        """
        run_async = getattr(self._session, "run_async", None)
        if run_async is None:
            raise InferenceError(
                "InferenceSession.run_async is not available in this onnxruntime "
                "version. Upgrade to onnxruntime>=1.16, or use async_run instead."
            )

        loop = asyncio.get_running_loop()
        future: asyncio.Future[list[np.ndarray]] = loop.create_future()
        fetch = output_names if output_names is not None else self._output_names
        delivery = _CallbackDelivery()

        def _settle() -> None:
            """Resolve the future once the ORT thread has left the callback.

            Runs on the event loop. Until the callback has flagged that it is
            done, it re-queues itself: each turn of the loop selects with a
            zero timeout, which releases the GIL so the ORT thread can finish.
            """
            if not delivery.returned:
                loop.call_soon(_settle)
                return
            if future.done():
                return
            if delivery.error:
                future.set_exception(InferenceError(f"Inference failed: {delivery.error}"))
            else:
                future.set_result(delivery.outputs)

        def _callback(
            outputs: list[np.ndarray],
            user_data: object,
            error: str | None,
        ) -> None:
            """Hand the result to the loop, then flag the callback as finished.

            ``call_soon_threadsafe`` wakes the loop with a ``send()`` on its
            self-pipe, which releases the GIL. Resolving the future from that
            wake-up let the awaiting coroutine drop the last reference to the
            session while this ORT thread still had Python left to run; the
            ``InferenceSession`` destructor then joined the pool holding the
            GIL and both threads waited forever. Setting ``returned`` as the
            last statement leaves this thread nothing but the return, and the
            loop resolves the future only after seeing it.
            """
            delivery.outputs = outputs
            delivery.error = error
            loop.call_soon_threadsafe(_settle)
            delivery.returned = True

        try:
            run_async(fetch, feeds, _callback, None)
        except Exception as exc:
            raise InferenceError(f"Inference failed: {exc}") from exc

        return await future
