"""Keep an upstream embedding or rerank model's batch queue on one event loop."""

from __future__ import annotations

import asyncio
import inspect
import threading
from concurrent.futures import Future
from typing import Any, Callable

from .cancel_hooks import RequestCancelledError, TorchCancelGuard


class _BatchCancellation:
    def __init__(self) -> None:
        self.events: list[threading.Event] = []

    def is_set(self) -> bool:
        # A single forward can serve multiple requests. Interrupt it only when
        # every active caller on this loop has been cancelled.
        return bool(self.events) and all(event.is_set() for event in self.events)


class BatchInferenceLoop:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ready: Future[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = Future()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._cancel = _BatchCancellation()

    async def _serve(self) -> None:
        stop = asyncio.Event()
        self._ready.set_result((asyncio.get_running_loop(), stop))
        await stop.wait()

    def _run_loop(self) -> None:
        try:
            # On shutdown asyncio.run cancels the idle upstream batch processor
            # and finalizes the event loop before the model can be discarded.
            asyncio.run(self._serve())
        except BaseException as exc:
            if not self._ready.done():
                self._ready.set_exception(exc)
            else:
                raise

    async def _invoke(
        self, model: Any, call: Callable[[], Any], cancel_event: threading.Event,
    ) -> Any:
        if cancel_event.is_set():
            raise RequestCancelledError("Cancelled before batch inference")

        self._cancel.events.append(cancel_event)
        try:
            # The guard must run on the thread where the upstream batch worker
            # calls forward. Keep the request owned until that batch settles.
            with TorchCancelGuard(model, self._cancel):
                result = call()
                if inspect.isawaitable(result):
                    result = await result
            if cancel_event.is_set():
                raise RequestCancelledError("Cancelled during batch inference")
            return result
        finally:
            self._cancel.events.remove(cancel_event)

    def run(
        self, model: Any, call: Callable[[], Any], cancel_event: threading.Event,
    ) -> Any:
        with self._lock:
            if self._closed:
                raise RuntimeError("Batch inference loop is closed")
            if self._thread is None:
                thread = threading.Thread(target=self._run_loop, name="xf-batch-inference", daemon=True)
                thread.start()
                self._thread = thread
            loop, _ = self._ready.result()
            future = asyncio.run_coroutine_threadsafe(self._invoke(model, call, cancel_event), loop)
        return future.result()

    def close(self, *, timeout: float | None = None) -> bool:
        """Close the drained loop and report whether its thread has exited."""
        with self._lock:
            thread = self._thread
            if not self._closed:
                self._closed = True
                if thread is not None and self._ready.exception() is None:
                    loop, stop = self._ready.result()
                    loop.call_soon_threadsafe(stop.set)
        if thread is None:
            return True
        thread.join(timeout=timeout)
        return not thread.is_alive()
