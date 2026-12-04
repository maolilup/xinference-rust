"""Dual-channel (independent control & data TCP) runtime loop for `xf_adapter`."""

from __future__ import annotations

import base64
import os
import socket
import threading
import time
from typing import Any, Dict, Optional, Tuple

from .cancel_hooks import RequestCancelledError
from .framing import (
    FRAME_CANCEL,
    FRAME_CANCEL_ACK,
    FRAME_CHUNK,
    FRAME_END,
    FRAME_ERROR,
    FRAME_GENERATION_INVALIDATED,
    FRAME_HELLO,
    FRAME_HELLO_ACK,
    FRAME_INVOKE,
    FRAME_PING,
    FRAME_PONG,
    FRAME_SHUTDOWN,
    HARD_MAX_DATA_CHUNK_BYTES,
    recv_frame,
    send_binary_chunk,
    send_json_frame,
)
from .inference_handlers import dispatch_mock_inference, dispatch_real_inference
from .model_engine import ModelEngineHost
from .realtime_host import RealtimeEndpointError
from .request_ledger import (
    GenerationInvalidatedError,
    InFlightEntry,
    RequestLedger,
    RequestRejectedError,
)
from .worker_diagnostics import classify_failure, report


def _parse_addr(addr: str) -> Tuple[str, int]:
    host, port_s = addr.rsplit(":", 1)
    return host, int(port_s)


class DualChannelHost:
    def __init__(
        self,
        *,
        runtime_id: str,
        generation: int,
        hello_token: str,
        control_addr: str,
        data_addr: str,
        env_probe: Dict[str, object],
        adapter_mode: str,
        cancel_wait_ms: int,
        settled_capacity: int,
        data_chunk_bytes: int,
        shutdown_grace_ms: int,
        max_in_flight: int = 1,
    ) -> None:
        self._runtime_id = runtime_id
        self._generation = generation
        self._hello_token = hello_token
        self._control_addr = _parse_addr(control_addr)
        self._data_addr = _parse_addr(data_addr)
        self._env_probe = env_probe
        self._adapter_mode = adapter_mode
        self._data_chunk_bytes = min(data_chunk_bytes, HARD_MAX_DATA_CHUNK_BYTES)
        self._shutdown_grace_seconds = shutdown_grace_ms / 1000.0

        self._ledger = RequestLedger(
            max_settled=settled_capacity,
            cancel_wait_ms=cancel_wait_ms,
            max_in_flight=max_in_flight,
        )
        self._engine = ModelEngineHost(max_in_flight, mock=adapter_mode == "mock")
        self._stop_event = threading.Event()
        self._control_send_lock = threading.Lock()
        self._data_send_lock = threading.Lock()
        self._control_sock: Optional[socket.socket] = None
        self._data_sock: Optional[socket.socket] = None
        self._invalidated_notified = False

        # Deterministic counters for M2 protocol verification
        self._stats_lock = threading.Lock()
        self._engine_exec_count = 0
        self._exec_by_seq: Dict[int, int] = {}

    def _connect_and_hello(self, addr: Tuple[str, int], role: str) -> socket.socket:
        sock = socket.create_connection(addr, timeout=10.0)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        payload = {
            "token": self._hello_token,
            "runtime_id": self._runtime_id,
            "generation": self._generation,
            "role": role,
            **self._env_probe,
        }
        send_json_frame(sock, FRAME_HELLO, 0, payload)
        ack = recv_frame(sock)
        if ack.frame_type != FRAME_HELLO_ACK:
            sock.close()
            raise RuntimeError(f"Expected HelloAck on {role}, got {ack.frame_type}")
        ack_body = ack.decode_json()
        if not ack_body.get("accepted"):
            sock.close()
            raise RuntimeError(f"Hello rejected on {role}: {ack_body.get('reason')}")
        sock.settimeout(None)
        return sock

    def _notify_invalidated_and_reset_data(
        self, reason: str, snapshot: Dict[str, int]
    ) -> None:
        with self._control_send_lock:
            if not self._invalidated_notified and self._control_sock is not None:
                self._invalidated_notified = True
                try:
                    send_json_frame(
                        self._control_sock,
                        FRAME_GENERATION_INVALIDATED,
                        0,
                        {"reason": reason, **snapshot},
                    )
                except OSError:
                    pass
        # Reset data channel immediately so no late or duplicate INVOKE can slip through.
        if self._data_sock is not None:
            try:
                self._data_sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._data_sock.close()
            except OSError:
                pass

    def _close_socket_quietly(self, sock: Optional[socket.socket]) -> None:
        if sock is None:
            return
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass

    def _control_loop(self) -> None:
        assert self._control_sock is not None
        while not self._stop_event.is_set():
            try:
                frame = recv_frame(self._control_sock)
            except (EOFError, OSError):
                self._stop_event.set()
                # Wake blocked `_data_loop` immediately so half-open data channel cannot keep running.
                self._close_socket_quietly(self._data_sock)
                break

            if frame.frame_type == FRAME_PING:
                with self._control_send_lock:
                    send_json_frame(self._control_sock, FRAME_PONG, frame.request_seq, {"ok": True})
            elif frame.frame_type == FRAME_CANCEL:
                status, invalidated, snap = self._ledger.record_cancel(frame.request_seq)
                with self._control_send_lock:
                    send_json_frame(
                        self._control_sock,
                        FRAME_CANCEL_ACK,
                        frame.request_seq,
                        {
                            "request_seq": frame.request_seq,
                            "status": status,
                            "generation_invalidated": invalidated,
                        },
                    )
                if invalidated:
                    self._notify_invalidated_and_reset_data(status, snap)
            elif frame.frame_type == FRAME_SHUTDOWN:
                self._stop_event.set()
                self._close_socket_quietly(self._data_sock)
                break

    def _health_watcher_loop(self) -> None:
        while not self._stop_event.wait(0.05):
            unhealthy = self._ledger.check_health()
            if unhealthy is not None:
                reason, snap = unhealthy
                self._notify_invalidated_and_reset_data(reason, snap)
                break

    def _record_exec(self, seq: int) -> None:
        with self._stats_lock:
            self._engine_exec_count += 1
            # Per-seq breakdown is kept only in `mock` test mode to avoid unbounded growth in production.
            if self._adapter_mode == "mock":
                self._exec_by_seq[seq] = self._exec_by_seq.get(seq, 0) + 1

    def _execute_request(
        self, entry: InFlightEntry, method: str, params: Dict[str, Any]
    ) -> None:
        assert self._data_sock is not None
        seq = entry.request_seq
        cancelled = False
        try:
            if method == "get_stats":
                with self._stats_lock:
                    res = {
                        "engine_exec_count": self._engine_exec_count,
                        "exec_by_seq": {str(k): v for k, v in self._exec_by_seq.items()},
                        "ledger": self._ledger.snapshot(),
                        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "xinference_model_uid": os.environ.get("XINFERENCE_MODEL_UID"),
                    }
                with self._data_send_lock:
                    send_json_frame(self._data_sock, FRAME_END, seq, {"result": res})
            elif method == "echo":
                self._record_exec(seq)
                with self._data_send_lock:
                    send_json_frame(
                        self._data_sock,
                        FRAME_END,
                        seq,
                        {"result": {"echo": params, "request_seq": seq}},
                    )
            elif method == "sleep_cancellable":
                self._record_exec(seq)
                duration_ms = int(params.get("duration_ms", 500))
                deadline = time.monotonic() + (duration_ms / 1000.0)
                while time.monotonic() < deadline:
                    if entry.cancel_event.wait(0.01):
                        cancelled = True
                        break
                if cancelled:
                    with self._data_send_lock:
                        send_json_frame(
                            self._data_sock,
                            FRAME_ERROR,
                            seq,
                            {"code": "cancelled", "message": "Request cancelled"},
                        )
                else:
                    with self._data_send_lock:
                        send_json_frame(
                            self._data_sock,
                            FRAME_END,
                            seq,
                            {"result": {"slept_ms": duration_ms, "request_seq": seq}},
                        )
            elif method == "flood_chunks":
                self._record_exec(seq)
                total_chunks = int(params.get("chunk_count", 256))
                chunk_size = min(
                    int(params.get("chunk_bytes", self._data_chunk_bytes)),
                    HARD_MAX_DATA_CHUNK_BYTES,
                )
                payload = b"X" * chunk_size
                for _ in range(total_chunks):
                    if entry.cancel_event.is_set() or self._stop_event.is_set():
                        cancelled = True
                        break
                    with self._data_send_lock:
                        send_binary_chunk(self._data_sock, seq, payload)
                if cancelled:
                    with self._data_send_lock:
                        send_json_frame(
                            self._data_sock,
                            FRAME_ERROR,
                            seq,
                            {"code": "cancelled", "message": "Stream cancelled"},
                        )
                else:
                    with self._data_send_lock:
                        send_json_frame(
                            self._data_sock,
                            FRAME_END,
                            seq,
                            {"result": {"chunks_sent": total_chunks}},
                        )
            elif method == "spawn_stubborn_child":
                import subprocess
                import sys

                self._record_exec(seq)
                marker = str(params.get("marker", "XF_STUBBORN"))
                child = subprocess.Popen(
                    [
                        sys.executable,
                        "-S",
                        "-B",
                        "-c",
                        f"import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(120) # {marker}",
                    ]
                )
                with self._data_send_lock:
                    send_json_frame(
                        self._data_sock,
                        FRAME_END,
                        seq,
                        {"result": {"child_pid": child.pid, "marker": marker}},
                    )
            elif method == "load_model":
                report("model_load", "started")
                self._record_exec(seq)
                def emit_progress(progress: Dict[str, Any]) -> None:
                    with self._data_send_lock:
                        send_json_frame(self._data_sock, FRAME_CHUNK, seq, progress)

                res = self._engine.load_model(
                    params, cancel_event=entry.cancel_event, emit_progress=emit_progress,
                )
                report("model_load", "succeeded")
                with self._data_send_lock:
                    send_json_frame(self._data_sock, FRAME_END, seq, {"result": res})
            elif method == "unload_model":
                self._record_exec(seq)
                res = self._engine.unload_model()
                with self._data_send_lock:
                    send_json_frame(self._data_sock, FRAME_END, seq, {"result": res})
            elif method == "get_realtime_endpoint":
                self._record_exec(seq)
                model_uid = str(params.get("model_uid") or "")
                replica_uid = os.environ.get("XINFERENCE_MODEL_UID") or f"{model_uid}-rep0"
                subject = str(params.get("subject") or "")
                task = str(params.get("task") or "audio.transcription")
                res = self._engine.issue_realtime_endpoint(model_uid, replica_uid, subject, task)
                with self._data_send_lock:
                    send_json_frame(self._data_sock, FRAME_END, seq, {"result": res})
            elif method == "get_runtime_context_length":
                self._record_exec(seq)
                if self._adapter_mode == "mock":
                    res = {"runtime_context_length": 4096}
                else:
                    res = {"runtime_context_length": self._engine.get_runtime_context_length()}
                with self._data_send_lock:
                    send_json_frame(self._data_sock, FRAME_END, seq, {"result": res})
            elif method == "apply_hot_reload_config":
                self._record_exec(seq)
                patch = params.get("model_config") or {}
                drain = float(params.get("drain_timeout") or 300.0)
                if self._adapter_mode == "mock":
                    res = {
                        "applied": True,
                        "weights_reused": True,
                        "model_config": dict(patch),
                    }
                else:
                    res = self._engine.apply_hot_reload(patch, drain_timeout=drain)
                with self._data_send_lock:
                    send_json_frame(self._data_sock, FRAME_END, seq, {"result": res})
            else:
                def _emit_json(chunk_obj: Dict[str, Any]) -> None:
                    with self._data_send_lock:
                        send_json_frame(self._data_sock, FRAME_CHUNK, seq, chunk_obj)

                def _emit_binary(chunk_bytes: bytes) -> None:
                    with self._data_send_lock:
                        send_binary_chunk(self._data_sock, seq, chunk_bytes)

                with self._engine.using_model() as model:
                    self._record_exec(seq)
                    if self._adapter_mode == "mock":
                        res = dispatch_mock_inference(
                            method, params, entry.cancel_event, _emit_json, _emit_binary
                        )
                    else:
                        res = dispatch_real_inference(
                            model,
                            method,
                            params,
                            entry.cancel_event,
                            _emit_json,
                            _emit_binary,
                            batch_loop=self._engine.batch_loop,
                        )
                with self._data_send_lock:
                    if self._adapter_mode == "mock" and res is None:
                        send_json_frame(
                            self._data_sock,
                            FRAME_ERROR,
                            seq,
                            {"code": "unknown_method", "message": f"Unknown method: {method}"},
                        )
                    else:
                        send_json_frame(self._data_sock, FRAME_END, seq, {"result": res})
        except RequestCancelledError as ce:
            cancelled = True
            try:
                with self._data_send_lock:
                    send_json_frame(
                        self._data_sock,
                        FRAME_ERROR,
                        seq,
                        {"code": "cancelled", "message": str(ce)},
                    )
            except OSError:
                pass
        except OSError as exc:
            if method == "load_model":
                report("model_load", "failed", classify_failure(exc))
        except Exception as exc:
            try:
                if method == "load_model":
                    from .launch_diagnostic import hub_launch_error

                    hub_error = hub_launch_error(exc)
                else:
                    hub_error = None
                report(
                    "model_load" if method == "load_model" else "inference",
                    "failed", hub_error or classify_failure(exc),
                )
                if hub_error:
                    err_code = hub_error
                elif isinstance(exc, (RealtimeEndpointError, RequestRejectedError)):
                    err_code = exc.code
                else:
                    err_code = "bad_request" if isinstance(exc, ValueError) else "execution_error"
                message = "Model Hub download failed" if hub_error else (str(exc).strip() or type(exc).__name__)
                with self._data_send_lock:
                    send_json_frame(
                        self._data_sock,
                        FRAME_ERROR,
                        seq,
                        {"code": err_code, "message": message},
                    )
            except OSError:
                pass
        finally:
            unhealthy = self._ledger.mark_completed(seq, cancelled=cancelled)
            if unhealthy is not None:
                reason, snap = unhealthy
                self._notify_invalidated_and_reset_data(reason, snap)

    def _data_loop(self) -> None:
        assert self._data_sock is not None
        while not self._stop_event.is_set():
            try:
                frame = recv_frame(self._data_sock)
            except (EOFError, OSError):
                self._stop_event.set()
                self._close_socket_quietly(self._control_sock)
                break

            if frame.frame_type != FRAME_INVOKE:
                continue

            body = frame.decode_json()
            method = body.get("method", "")
            params = body.get("params") or {}

            # Diagnostics read-only query bypasses seq ledger so tests can inspect ledger state
            # even after rejections without mutating engine_exec_count.
            if method == "get_stats" and frame.request_seq == 0:
                with self._stats_lock:
                    res = {
                        "engine_exec_count": self._engine_exec_count,
                        "exec_by_seq": {str(k): v for k, v in self._exec_by_seq.items()},
                        "ledger": self._ledger.snapshot(),
                    }
                try:
                    with self._data_send_lock:
                        send_json_frame(self._data_sock, FRAME_END, 0, {"result": res})
                except OSError:
                    break
                continue

            try:
                entry = self._ledger.admit_invoke(frame.request_seq)
            except RequestRejectedError as rej:
                try:
                    with self._data_send_lock:
                        send_json_frame(
                            self._data_sock,
                            FRAME_ERROR,
                            frame.request_seq,
                            {"code": rej.code, "message": rej.message},
                        )
                except OSError:
                    break
                continue
            except GenerationInvalidatedError as inv:
                self._notify_invalidated_and_reset_data(inv.reason, inv.snapshot)
                break

            # Run admitted request on worker thread so data loop keeps reading frames
            # (allowing immediate in-flight duplicate INVOKE detection!).
            worker = threading.Thread(
                target=self._execute_request,
                args=(entry, method, params),
                daemon=True,
            )
            worker.start()

    def run(self) -> None:
        self._control_sock = self._connect_and_hello(self._control_addr, "control")
        self._data_sock = self._connect_and_hello(self._data_addr, "data")

        ctrl_thread = threading.Thread(target=self._control_loop, daemon=True)
        watch_thread = threading.Thread(target=self._health_watcher_loop, daemon=True)
        ctrl_thread.start()
        watch_thread.start()

        try:
            self._data_loop()
        finally:
            shutdown_deadline = time.monotonic() + self._shutdown_grace_seconds

            def remaining() -> float:
                return max(0.0, shutdown_deadline - time.monotonic())

            if self._invalidated_notified and ctrl_thread.is_alive():
                # Let the coordinator read FRAME_GENERATION_INVALIDATED and send FRAME_SHUTDOWN
                # before tearing down the control socket (prevents Windows WSAECONNRESET 10054).
                ctrl_thread.join(timeout=min(0.5, remaining()))
            self._stop_event.set()
            for sock in (self._data_sock, self._control_sock):
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass
                    try:
                        sock.close()
                    except OSError:
                        pass
            try:
                self._engine.shutdown(timeout=remaining())
            except Exception:
                pass
            ctrl_thread.join(timeout=remaining())
            watch_thread.join(timeout=remaining())
