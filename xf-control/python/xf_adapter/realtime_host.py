"""Persistent upstream RealtimeRuntime host shared by real and mock audio models."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import os
import threading
from concurrent.futures import Future
from typing import Any, Callable, Dict, Iterator, Optional


class RealtimeEndpointError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def supports_realtime(model: Any) -> bool:
    return callable(getattr(model, "get_realtime_capabilities", None)) and callable(
        getattr(model, "create_realtime_session", None)
    )


class _MockRealtimeSession:
    def __init__(self, config: Dict[str, Any]) -> None:
        self._task = config.get("task", "audio.transcription")
        self._outputs: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
        self._received_bytes = 0
        self._frames = 0

    def notify_input(self, size: int) -> None:
        self._received_bytes += size

    def request_input_end(self) -> None:
        pass

    def request_cancel(self) -> None:
        pass

    async def receive_input(self, frame: bytes) -> None:
        self._frames += 1
        await self._outputs.put(
            {
                "event": "transcription.delta",
                "task": self._task,
                "text": f"mock-rt:{len(frame)}",
            }
        )

    async def finish_input(self) -> None:
        await self._outputs.put(
            {
                "event": "transcription.completed",
                "task": self._task,
                "total_bytes": self._received_bytes,
                "frames": self._frames,
            }
        )
        await self._outputs.put(None)

    async def iter_outputs(self):
        while True:
            item = await self._outputs.get()
            if item is None:
                break
            yield item

    def observations(self) -> Dict[str, Any]:
        return {"mock": True, "frames": self._frames, "bytes": self._received_bytes}

    async def close(self, reason: str = "closed") -> None:
        await self._outputs.put(None)


class MockRealtimeAdapter:
    def get_realtime_capabilities(self) -> Dict[str, Any]:
        return {
            "protocol_versions": [1],
            "tasks": {
                "audio.transcription": {
                    "input_audio": ["pcm16"],
                    "events": ["transcription.delta", "transcription.completed"],
                }
            },
        }

    def create_realtime_session(self, config: Dict[str, Any], runtime: Any) -> _MockRealtimeSession:
        return _MockRealtimeSession(config)


class RealtimeRuntimeHost:
    """Hosts the upstream listener on a single loop for the replica process."""

    def __init__(self) -> None:
        self._loop_lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._operations = asyncio.Lock()
        self._inference_lock = asyncio.Lock()
        self._runtime: Any = None
        self._stop_future: Optional[Future[None]] = None

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._loop_lock:
            if self._loop is None:
                loop = asyncio.new_event_loop()

                def run() -> None:
                    asyncio.set_event_loop(loop)
                    loop.run_forever()

                threading.Thread(target=run, name="xf-realtime-loop", daemon=True).start()
                self._loop = loop
            return self._loop

    @property
    def draining(self) -> bool:
        runtime = self._runtime
        return runtime is not None and runtime.draining

    @contextlib.contextmanager
    def file_inference(self) -> Iterator[None]:
        """Run ordinary inference under the same lock used by realtime native calls."""
        loop = self._ensure_loop()
        asyncio.run_coroutine_threadsafe(self._inference_lock.acquire(), loop).result()
        try:
            yield
        finally:
            loop.call_soon_threadsafe(self._inference_lock.release)

    def issue_endpoint(
        self,
        *,
        model: Any,
        model_uid: str,
        replica_model_uid: str,
        subject: str,
        task: str,
        admission: Callable[[], bool],
    ) -> Dict[str, Any]:
        from xinference.core.realtime.protocol import RealtimeLimits  # type: ignore

        if not supports_realtime(model):
            raise RealtimeEndpointError("unsupported_task", "Model has no realtime input adapter")
        loop = self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(
            self._issue_endpoint(model, model_uid, replica_model_uid, subject, task, admission),
            loop,
        )
        try:
            return future.result(timeout=RealtimeLimits.start_timeout)
        except TimeoutError as exc:
            raise RealtimeEndpointError("endpoint_unavailable", "Realtime endpoint is not ready") from exc

    async def _issue_endpoint(
        self,
        model: Any,
        model_uid: str,
        replica_model_uid: str,
        subject: str,
        task: str,
        admission: Callable[[], bool],
    ) -> Dict[str, Any]:
        from xinference.core.realtime.protocol import RealtimeError, RealtimeLimits  # type: ignore
        from xinference.core.realtime.runtime import RealtimeRuntime  # type: ignore

        async with self._operations:
            if self._runtime is None:
                if not model.get_realtime_capabilities().get("tasks"):
                    raise RealtimeEndpointError("unsupported_task", "Model has no realtime input adapter")
                max_sessions = int(
                    os.environ.get(
                        "XINFERENCE_REALTIME_MAX_SESSIONS",
                        str(getattr(model, "realtime_max_sessions", 1)),
                    )
                )
                if not 1 <= max_sessions <= 128:
                    raise ValueError("XINFERENCE_REALTIME_MAX_SESSIONS must be in [1, 128]")
                runtime = RealtimeRuntime(
                    model,
                    model_uid=model_uid,
                    replica_model_uid=replica_model_uid or f"{model_uid}-rep0",
                    limits=RealtimeLimits(max_sessions=max_sessions),
                    inference_lock=self._inference_lock,
                    admission=admission,
                )
                # A waiting caller may time out while this coroutine still owns startup.
                self._runtime = runtime
                try:
                    await runtime.start("127.0.0.1")
                except BaseException:
                    # startup failed; retain the runtime only if cleanup fails too.
                    await runtime.stop()
                    self._runtime = None
                    raise
            try:
                issue = self._runtime.issue_ticket
                # 4.3 can account for tickets still awaiting the WebSocket upgrade.
                # Never retry a failed issue: the first call may already own a slot.
                if "reserve" in inspect.signature(issue).parameters:
                    return issue(subject, task, reserve=True)
                # Earlier runtimes only check capacity during HTTP upgrade. Give
                # the supervisor a chance to choose another replica beforehand.
                if (task in self._runtime.capabilities.get("tasks", {})
                        and self._runtime.active_count >= self._runtime.limits.max_sessions):
                    raise RealtimeEndpointError("capacity_exceeded", "Realtime capacity unavailable")
                return issue(subject, task)
            except RealtimeError as exc:
                raise RealtimeEndpointError(exc.code, str(exc)) from exc

    async def _stop_runtime(self) -> None:
        async with self._operations:
            if self._runtime is not None:
                await self._runtime.stop()
                self._runtime = None

    def stop(self, *, timeout: float | None = None) -> None:
        loop = self._loop
        if loop is None:
            return
        if timeout is None:
            from xinference.core.realtime.protocol import RealtimeLimits  # type: ignore

            timeout = RealtimeLimits.drain_timeout

        if self._stop_future is None:
            self._stop_future = asyncio.run_coroutine_threadsafe(self._stop_runtime(), loop)
        # A timed-out waiter leaves this future and the runtime owned for the next stop.
        try:
            self._stop_future.result(timeout=timeout)
        except TimeoutError as exc:
            raise RealtimeEndpointError("endpoint_unavailable", "Realtime native work is still draining") from exc
        self._stop_future = None
