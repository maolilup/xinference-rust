"""Persistent upstream RealtimeRuntime host shared by real and mock audio models."""

from __future__ import annotations

import asyncio
import threading
from typing import Any, Dict, Optional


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


class _MockRealtimeAdapter:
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
    """Manages an asyncio event loop thread hosting upstream `RealtimeRuntime`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._runtime: Any = None
        self._model_key: Optional[int] = None

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is not None:
            return self._loop
        ready = threading.Event()
        holder: Dict[str, asyncio.AbstractEventLoop] = {}

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            holder["loop"] = loop
            ready.set()
            loop.run_forever()
            loop.close()

        thread = threading.Thread(target=_runner, name="xf-realtime-loop", daemon=True)
        thread.start()
        ready.wait(timeout=5.0)
        self._loop = holder["loop"]
        self._thread = thread
        return self._loop

    def issue_endpoint(
        self,
        *,
        model: Any,
        model_uid: str,
        replica_model_uid: str,
        subject: str,
        task: str,
        is_mock: bool,
    ) -> Dict[str, Any]:
        from xinference.core.realtime.runtime import RealtimeRuntime  # type: ignore

        target_model = _MockRealtimeAdapter() if is_mock else model
        if target_model is None:
            raise RuntimeError("No model loaded")
        if not (
            callable(getattr(target_model, "get_realtime_capabilities", None))
            and callable(getattr(target_model, "create_realtime_session", None))
        ):
            raise RuntimeError("Model does not support realtime sessions")

        with self._lock:
            loop = self._ensure_loop()
            model_id = id(target_model)
            if self._runtime is None or self._model_key != model_id or self._runtime.draining:
                if self._runtime is not None:
                    old_rt = self._runtime
                    self._runtime = None
                    try:
                        asyncio.run_coroutine_threadsafe(old_rt.stop(), loop).result(timeout=10.0)
                    except Exception:
                        pass
                runtime = RealtimeRuntime(
                    target_model,
                    model_uid=model_uid,
                    replica_model_uid=replica_model_uid or f"{model_uid}-rep0",
                )
                asyncio.run_coroutine_threadsafe(runtime.start("127.0.0.1"), loop).result(timeout=10.0)
                self._runtime = runtime
                self._model_key = model_id
            return self._runtime.issue_ticket(subject, task)

    def stop(self) -> None:
        with self._lock:
            rt = self._runtime
            loop = self._loop
            self._runtime = None
            self._model_key = None
            if rt is not None and loop is not None:
                try:
                    asyncio.run_coroutine_threadsafe(rt.stop(), loop).result(timeout=10.0)
                except Exception:
                    pass
            if loop is not None and loop.is_running():
                loop.call_soon_threadsafe(loop.stop)
                if self._thread is not None:
                    self._thread.join(timeout=2.0)
            self._loop = None
            self._thread = None
