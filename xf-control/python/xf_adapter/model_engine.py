"""Thin non-Xoscar model adapter for v4.2.0 model instantiation & lifecycle.

Imports ONLY the single requested modality (`audio` / `LLM` / `embedding` / `rerank` / `image`)
instead of `xinference.model.core.create_model_instance`, avoiding eager cross-modality imports.
Uses a reader/writer lifecycle guard so `unload_model()` waits for all active inference calls
to exit cleanly while allowing concurrent multiplexed calls when `max_in_flight > 1`.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import importlib
import os
import sys
import threading
import time
import types
from typing import Any, Dict, Iterator, Optional

from .batch_inference_loop import BatchInferenceLoop
from .multimodal_engine import normalize_model_engine
from .realtime_host import (
    MockRealtimeAdapter,
    RealtimeEndpointError,
    RealtimeRuntimeHost,
    supports_realtime,
)
from .request_ledger import RequestRejectedError


@contextlib.contextmanager
def _windows_checkpoint_links(model):
    """Resolve HF symlinks only at the native reader boundary during worker load."""
    directory = getattr(model, "_model_path", None) or getattr(model, "model_path", None)
    if os.name != "nt" or not directory or not os.path.isdir(directory):
        yield
        return
    with os.scandir(directory) as entries:
        linked = any(e.name.endswith(".safetensors") and e.is_symlink() for e in entries)
    if not linked:
        yield
        return
    from transformers import modeling_utils

    original = modeling_utils.safe_open

    def open_checkpoint(filename, *args, **kwargs):
        if os.path.islink(filename):
            filename = os.path.realpath(filename)
        return original(filename, *args, **kwargs)

    modeling_utils.safe_open = open_checkpoint
    try:
        yield
    finally:
        modeling_utils.safe_open = original


def _wrap_cache_method_two_tier(cls: Any) -> None:
    """Wrap `CacheManager.cache` (or any subclass overriding `cache`, such as
    `LLMCacheManager`, `EmbeddingCacheManager`, `RerankCacheManager`) with two-tier lookup:

    1. Check writable instance cache (`XINFERENCE_CACHE_DIR/v2/...`) first so freshly
       downloaded weights are automatically reused.
    2. Check optional read-only shared cache (`XF_READONLY_CACHE_DIR/v2/...`) without
       creating any lock files or writing anything to the read-only directory.
    3. On miss in both, delegate to upstream `orig_cache` which writes exclusively into
       the writable instance cache (`xinference.constants.XINFERENCE_CACHE_DIR`).
    """
    # Inspect `cls.__dict__` directly (NEVER `getattr`, which inherits the flag from `CacheManager`!)
    if cls.__dict__.get("_xf_two_tier_wrapped", False):
        return
    if "cache" not in cls.__dict__:
        return
    orig_cache = cls.__dict__["cache"]

    def _two_tier_cache(self: Any) -> str:
        check_source = getattr(self, "_check_source", None)

        writable_dir = self.get_cache_dir()
        if self.get_cache_status():
            if callable(check_source):
                check_source(may_record=False)
            return writable_dir

        ro_root = os.environ.get("XF_READONLY_CACHE_DIR", "").strip()
        if ro_root:
            ro_v2 = os.path.join(ro_root, "v2") if os.path.basename(ro_root) != "v2" else ro_root
            v2_prefix = getattr(self, "_v2_cache_dir_prefix", "")
            try:
                rel = os.path.relpath(writable_dir, v2_prefix) if v2_prefix else os.path.basename(writable_dir)
            except ValueError:
                rel = os.path.basename(writable_dir)
            if rel and not rel.startswith("..") and not os.path.isabs(rel):
                ro_candidate = os.path.join(ro_v2, rel)
                if os.path.exists(ro_candidate):
                    prev_dir = getattr(self, "_cache_dir", writable_dir)
                    prev_prefix = getattr(self, "_v2_cache_dir_prefix", v2_prefix)
                    orig_get_for_spec = getattr(type(self), "get_cache_dir_for_spec", None)
                    bound_spec_override = False
                    try:
                        self._cache_dir = ro_candidate
                        if hasattr(self, "_v2_cache_dir_prefix"):
                            self._v2_cache_dir_prefix = ro_v2
                        if self.get_cache_status():
                            if callable(check_source):
                                if callable(orig_get_for_spec):
                                    self.get_cache_dir_for_spec = (
                                        lambda mn, sp, _fn=orig_get_for_spec, _rv2=ro_v2: os.path.join(
                                            _rv2, os.path.basename(_fn(mn, sp))
                                        )
                                    )
                                    bound_spec_override = True
                                check_source(may_record=False)
                            return ro_candidate
                    finally:
                        self._cache_dir = prev_dir
                        if hasattr(self, "_v2_cache_dir_prefix"):
                            self._v2_cache_dir_prefix = prev_prefix
                        if bound_spec_override and "get_cache_dir_for_spec" in self.__dict__:
                            del self.__dict__["get_cache_dir_for_spec"]

        return orig_cache(self)

    cls.cache = _two_tier_cache
    cls._xf_two_tier_wrapped = True


def _install_lazy_model_pkg_shim() -> None:
    """Bypass `xinference/model/__init__.py`'s eager 8-modality `_install()` cascade.

    `XINFERENCE_CACHE_DIR` points to the server-configured writable instance cache root
    (e.g., `<XINFERENCE_HOME>/cache` or custom `XINFERENCE_WRITABLE_CACHE_DIR` parent),
    while `XF_READONLY_CACHE_DIR` serves strictly as a read-only fallback via two-tier lookup.
    """
    cache_override = os.environ.get("XINFERENCE_CACHE_DIR", "").strip()
    registry_dir = os.environ.get("XF_MODEL_REGISTRY_DIR", "").strip()
    if cache_override or registry_dir:
        import xinference.constants as _xf_const  # type: ignore

        if cache_override:
            _xf_const.XINFERENCE_CACHE_DIR = cache_override
        if registry_dir:
            _xf_const.XINFERENCE_MODEL_DIR = registry_dir

    if "xinference.model" not in sys.modules:
        import xinference  # type: ignore

        model_pkg_dir = os.path.join(
            os.path.dirname(os.path.abspath(xinference.__file__)), "model"
        )
        pkg = types.ModuleType("xinference.model")
        pkg.__file__ = os.path.join(model_pkg_dir, "__init__.py")
        pkg.__path__ = [model_pkg_dir]
        pkg.__package__ = "xinference.model"
        sys.modules["xinference.model"] = pkg

        if getattr(xinference, "__version__", None) == "4.2.0":
            from .registry_imports import install_lazy_registry_lookup
            from .worker_type_imports import install_worker_types_finder

            install_lazy_registry_lookup()
            install_worker_types_finder()

    from xinference.model.cache_manager import CacheManager  # type: ignore

    _wrap_cache_method_two_tier(CacheManager)


class _StageTimer:
    """Monotonic splits. Diagnostics travel only in the worker reply."""

    def __init__(self, *, measure_imports=False):
        self.values = {}
        self._snapshot = None
        if measure_imports:
            from .import_metrics import snapshot
            self._snapshot = snapshot()
        self._last = time.perf_counter()

    def mark(self, stage: str) -> None:
        now = time.perf_counter()
        self.values[stage] = round((now - self._last) * 1000, 3)
        self._last = now
        if self._snapshot and stage in ("bootstrap_ms", "llm_import_ms"):
            from .import_metrics import record
            self._snapshot = record(self.values, stage[:-3], self._snapshot)


def _ensure_builtin_registered(
    model_type: str,
    model_name: str | None = None,
    model_engine: str | None = None,
    *,
    model_worker: bool = False,
    timer: _StageTimer | None = None,
) -> None:
    _install_lazy_model_pkg_shim()
    if timer:
        timer.mark("bootstrap_ms")
        timer.values["registration"] = "full"
    if model_type == "LLM":
        from .llm_lazy_registry import register_single_llm_engine_and_family

        if register_single_llm_engine_and_family(
            model_name, model_engine, model_worker=model_worker,
            mark=timer.mark if timer else None,
        ):
            if timer:
                timer.values["registration"] = "single_engine"
            from xinference.model.llm.cache_manager import LLMCacheManager  # type: ignore

            _wrap_cache_method_two_tier(LLMCacheManager)
            return

    mod_map = {
        "LLM": "xinference.model.llm",
        "audio": "xinference.model.audio",
        "embedding": "xinference.model.embedding",
        "rerank": "xinference.model.rerank",
        "image": "xinference.model.image",
        "video": "xinference.model.video",
        "world": "xinference.model.world",
        "flexible": "xinference.model.flexible",
    }
    mod_name = mod_map.get(model_type)
    if not mod_name:
        return
    if model_type == "embedding":
        from .embedding_lazy_registry import register_single_embedding_family

        registered = register_single_embedding_family(model_name, model_engine)
    else:
        registered = False
    if registered and timer:
        timer.values["registration"] = "single_embedding"
    if not registered:
        mod = importlib.import_module(mod_name)
        if timer:
            timer.mark("fallback_import_ms")
        reg_fn = getattr(mod, "register_builtin_model", None)
        if callable(reg_fn):
            reg_fn()
    if model_type == "LLM":
        from xinference.model.llm.cache_manager import LLMCacheManager  # type: ignore

        _wrap_cache_method_two_tier(LLMCacheManager)
    elif model_type == "embedding":
        from xinference.model.embedding.cache_manager import EmbeddingCacheManager  # type: ignore

        _wrap_cache_method_two_tier(EmbeddingCacheManager)
    elif model_type == "rerank":
        from xinference.model.rerank.cache_manager import RerankCacheManager  # type: ignore

        _wrap_cache_method_two_tier(RerankCacheManager)


def _create_single_modality_instance(params: Dict[str, Any]) -> Any:
    from xinference.model.utils import resolve_download_hub  # type: ignore

    model_uid = params["model_uid"]
    model_type = params["model_type"]
    model_name = params["model_name"]
    model_engine = normalize_model_engine(model_type, params.get("model_engine"))
    model_format = params.get("model_format")
    model_size = params.get("model_size_in_billions")
    quantization = params.get("quantization")
    download_hub = params.get("download_hub")
    model_path = params.get("model_path")
    extra_kwargs = dict(params.get("kwargs") or {})
    extra_kwargs.pop("model_engine", None)

    resolved_hub = resolve_download_hub(download_hub, model_path)
    if model_type != "LLM":
        extra_kwargs.pop("enable_thinking", None)
    if model_type in {"audio", "rerank", "image", "video", "world", "flexible"} or (
        model_type == "embedding" and model_engine and model_engine.lower() != "vllm"
    ):
        extra_kwargs.pop("trust_remote_code", None)

    if model_type == "audio":
        from xinference.model.audio.core import create_audio_model_instance  # type: ignore

        return create_audio_model_instance(
            model_uid,
            model_name,
            resolved_hub,
            model_path,
            model_engine=model_engine,
            quantization=quantization,
            **extra_kwargs,
        )
    if model_type == "LLM":
        from xinference.model.llm.core import create_llm_model_instance  # type: ignore

        return create_llm_model_instance(
            model_uid,
            model_name,
            model_engine,
            model_format,
            model_size,
            quantization,
            None,
            resolved_hub,
            model_path,
            **extra_kwargs,
        )
    if model_type == "embedding":
        from xinference.model.embedding.core import create_embedding_model_instance  # type: ignore

        return create_embedding_model_instance(
            model_uid,
            model_name,
            model_engine,
            model_format,
            quantization,
            resolved_hub,
            model_path,
            **extra_kwargs,
        )
    if model_type == "rerank":
        from xinference.model.rerank.core import create_rerank_model_instance  # type: ignore

        return create_rerank_model_instance(
            model_uid,
            model_name,
            model_engine,
            model_format,
            quantization,
            resolved_hub,
            model_path,
            **extra_kwargs,
        )
    if model_type == "image":
        from xinference.model.image.core import create_image_model_instance  # type: ignore

        for key, value in (("model_engine", model_engine), ("model_format", model_format), ("quantization", quantization)):
            if value is not None:
                extra_kwargs[key] = value
        return create_image_model_instance(
            model_uid,
            model_name,
            None,
            resolved_hub,
            model_path,
            **extra_kwargs,
        )
    if model_type == "video":
        from xinference.model.video.core import create_video_model_instance  # type: ignore

        return create_video_model_instance(
            model_uid,
            model_name,
            download_hub=resolved_hub,
            model_path=model_path,
            model_engine=model_engine,
            model_format=model_format,
            quantization=quantization,
            **extra_kwargs,
        )
    if model_type == "world":
        from xinference.model.world.core import create_world_model_instance  # type: ignore

        return create_world_model_instance(
            model_uid,
            model_name,
            download_hub=resolved_hub,
            model_path=model_path,
            model_engine=model_engine,
            **extra_kwargs,
        )
    if model_type == "flexible":
        from xinference.model.flexible.core import create_flexible_model_instance  # type: ignore

        return create_flexible_model_instance(
            model_uid,
            model_name,
            model_path=model_path,
            **extra_kwargs,
        )
    from xinference.model.core import create_model_instance  # type: ignore

    return create_model_instance(
        model_uid=model_uid,
        model_type=model_type,
        model_name=model_name,
        model_engine=model_engine,
        model_format=model_format,
        model_size_in_billions=model_size,
        quantization=quantization,
        download_hub=download_hub,
        model_path=model_path,
        **extra_kwargs,
    )


class ModelEngineHost:
    """Loads and hosts a v4.2.0 model instance directly without Xoscar Actor/SubPool."""

    def __init__(self, max_in_flight: int = 1, *, mock: bool = False) -> None:
        self._lifecycle_lock = threading.Lock()
        self._cond = threading.Condition()
        self._model: Any = None
        self._mock_model = MockRealtimeAdapter() if mock else None
        self._meta: Dict[str, Any] = {}
        self._max_in_flight = max_in_flight
        self._active_calls: int = 0
        self._active_realtime = 0
        self._reconfiguring = False
        self._quarantined = False
        self._realtime = RealtimeRuntimeHost()
        self._batch_loop: BatchInferenceLoop | None = None

    def load_model(
        self, params: Dict[str, Any], *, cancel_event=None, emit_progress=None
    ) -> Dict[str, Any]:
        with self._lifecycle_lock, self._cond:
            if self._model is not None:
                raise RuntimeError("A model is already loaded in this adapter process")
            if self._quarantined:
                raise RuntimeError("Adapter is currently unloading")
            t0 = time.perf_counter()
            from .import_metrics import observe_sdk
            llm = params["model_type"] == "LLM"
            timer = _StageTimer(measure_imports=llm)
            with observe_sdk(timer.values) if llm else contextlib.nullcontext():
                _ensure_builtin_registered(
                    params["model_type"],
                    model_name=params.get("model_name"),
                    model_engine=params.get("model_engine"),
                    model_worker=True, timer=timer,
                )
                timer.mark("registry_finish_ms")
            t1 = time.perf_counter()
            progress_context = contextlib.nullcontext()
            if emit_progress is not None and cancel_event is not None:
                from .launch_download_progress import report_model_downloads

                progress_context = report_model_downloads(cancel_event, emit_progress)
            with progress_context:
                try:
                    created = _create_single_modality_instance(params)
                except ValueError as error:
                    from .launch_diagnostic import check_gguf_engine_dependency

                    check_gguf_engine_dependency(params, error)
                    raise
                t2 = time.perf_counter()
                model = created[0] if isinstance(created, tuple) else created
                needs_checkpoint_reader = (
                    os.name == "nt" and params["model_type"] in ("embedding", "rerank", "LLM")
                    and params.get("model_format") != "ggufv2"
                )
                placement = contextlib.nullcontext()
                if (timer.values.get("registration") == "single_engine"
                        and params.get("model_format") == "ggufv2"
                        and str(params.get("model_engine")).lower() == "llama.cpp"):
                    from .gguf_estimate_cache import measure_placement
                    placement = measure_placement(timer.values)
                reader = _windows_checkpoint_links(model) if needs_checkpoint_reader else contextlib.nullcontext()
                with reader, placement:
                    model.load()
                t3 = time.perf_counter()

            cuda_allocated_mib = None
            device_str = getattr(model, "_device", None)
            try:
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None and torch_mod.cuda.is_available():
                    cuda_allocated_mib = round(
                        torch_mod.cuda.memory_allocated() / (1024 * 1024), 2
                    )
            except Exception:
                pass

            family = getattr(model, "model_family", None)
            spec = getattr(model, "model_spec", None)
            abilities = getattr(family, "model_ability", None)
            if abilities is None:
                abilities = getattr(spec, "model_ability", None)
            ctx_len = getattr(family, "context_length", None)
            if ctx_len is None:
                ctx_len = getattr(spec, "context_length", None)

            self._model = model
            if params["model_type"] in ("embedding", "rerank", "audio"):
                self._batch_loop = BatchInferenceLoop()
            self._meta = {
                "model_uid": params["model_uid"],
                "model_type": params["model_type"],
                "model_name": params["model_name"],
                "model_engine": params.get("model_engine"),
                "model_class": type(model).__name__,
                "model_ability": list(abilities or []),
                "context_length": ctx_len,
                "device": str(device_str) if device_str is not None else None,
                "register_ms": round((t1 - t0) * 1000.0, 2),
                "create_ms": round((t2 - t1) * 1000.0, 2),
                "model_load_ms": round((t3 - t2) * 1000.0, 2),
                "load_elapsed_ms": round((t3 - t0) * 1000.0, 2),
                "cuda_allocated_mib": cuda_allocated_mib,
            }
            timer.values["post_load_ms"] = round((time.perf_counter() - t3) * 1000, 3)
            return {"status": "loaded", **self._meta, "_xf_timing": timer.values}

    @property
    def batch_loop(self) -> BatchInferenceLoop | None:
        """Only borrow this loop while holding an active model call."""
        return self._batch_loop

    @contextlib.contextmanager
    def using_model(self) -> Iterator[Any]:
        with self._cond:
            if self._reconfiguring or self._quarantined or self._realtime.draining:
                raise RequestRejectedError("replica_busy", "Model is draining")
            model = self._model if self._model is not None else self._mock_model
            if model is None:
                raise RuntimeError("No model loaded")
            if self._active_calls + self._active_realtime >= self._max_in_flight:
                raise RequestRejectedError("replica_busy", "Model request limit reached")
            self._active_calls += 1
        try:
            if model is not self._mock_model and supports_realtime(model):
                with self._realtime.file_inference():
                    with self._cond:
                        if self._quarantined or self._realtime.draining:
                            raise RequestRejectedError("replica_busy", "Model is draining")
                    yield model
            else:
                yield model
        finally:
            with self._cond:
                self._active_calls -= 1
                if self._active_calls == 0:
                    self._cond.notify_all()

    def issue_realtime_endpoint(
        self, model_uid: str, replica_model_uid: str, subject: str, task: str
    ) -> Dict[str, Any]:
        with self._lifecycle_lock:
            if self._quarantined or self._realtime.draining:
                raise RealtimeEndpointError("endpoint_unavailable", "Realtime endpoint is draining")
            model = self._mock_model if self._mock_model is not None else self._model
            if model is None:
                raise RealtimeEndpointError("endpoint_unavailable", "No model loaded")
            return self._realtime.issue_endpoint(
                model=model,
                model_uid=model_uid,
                replica_model_uid=replica_model_uid,
                subject=subject,
                task=task,
                admission=self._admit_realtime,
            )

    def _admit_realtime(self) -> bool:
        handler = asyncio.current_task()
        assert handler is not None
        with self._cond:
            if self._reconfiguring or self._quarantined:
                return False
            if self._active_calls + self._active_realtime >= self._max_in_flight:
                return False
            self._active_realtime += 1
            # Upstream settles native invocation and session cleanup before this task exits.
            handler.add_done_callback(self._release_realtime)
        return True

    def _release_realtime(self, _handler: asyncio.Task) -> None:
        with self._cond:
            self._active_realtime -= 1
            self._cond.notify_all()

    def shutdown(self, *, timeout: float) -> bool:
        """Try to clean up an exiting worker within the remaining IPC grace period."""
        deadline = time.monotonic() + timeout
        if not self._lifecycle_lock.acquire(timeout=timeout):
            return False
        try:
            with self._cond:
                self._quarantined = True
            self._realtime.stop(timeout=max(0.0, deadline - time.monotonic()))
            if self._batch_loop is None:
                return True
            with self._cond:
                drained = self._cond.wait_for(
                    lambda: self._active_calls == 0,
                    timeout=max(0.0, deadline - time.monotonic()),
                )
            if not drained:
                return False
            return self._close_batch_loop(timeout=max(0.0, deadline - time.monotonic()))
        finally:
            self._lifecycle_lock.release()

    def _close_batch_loop(self, *, timeout: float | None = None) -> bool:
        if self._batch_loop is not None and not self._batch_loop.close(timeout=timeout):
            return False
        self._batch_loop = None
        return True

    def get_runtime_context_length(self) -> Optional[int]:
        """Query `model.get_runtime_context_length()` and normalize positive non-bool int."""
        with self.using_model() as model:
            fn = getattr(model, "get_runtime_context_length", None)
            if not callable(fn):
                return None
            raw = fn()
            if isinstance(raw, bool):
                return None
            if isinstance(raw, int) and raw > 0:
                return int(raw)
            try:
                from xinference.model.llm.context_length import (  # type: ignore
                    normalize_runtime_positive_int,
                )

                val = normalize_runtime_positive_int(raw)
                return int(val) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else None
            except Exception:
                return None

    def apply_hot_reload(
        self, model_config: Dict[str, Any], drain_timeout: float = 300.0
    ) -> Dict[str, Any]:
        """Drain active inference calls (up to drain_timeout) and apply in-place config patch."""
        desired = model_config.get("reasoning_content")
        if set(model_config) != {"reasoning_content"} or type(desired) is not bool:
            raise ValueError("Hot reload requires a boolean reasoning_content setting")
        deadline = time.monotonic() + max(0.1, float(drain_timeout))
        with self._lifecycle_lock, self._cond:
            if self._quarantined or self._realtime.draining:
                raise RuntimeError("Model is draining")
            model = self._model
            if model is None:
                raise RuntimeError("No model loaded")
            reload = getattr(model, "reload", None)
            get_config = getattr(model, "get_reload_config", None)
            if not callable(reload) or not callable(get_config):
                raise ValueError("This model does not support hot reload")
            self._reconfiguring = True
            try:
                while self._active_calls or self._active_realtime:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RequestRejectedError(
                            "replica_busy", f"Timed out draining active calls after {drain_timeout}s"
                        )
                    self._cond.wait(timeout=remaining)
                if "reasoning_content" not in get_config().get("hot_parameters", ()):
                    raise ValueError("This model does not support reasoning-content parsing")
                reload(model_config, lambda _stage: None)
                applied = get_config().get("model_config", {}).get("reasoning_content")
                actual = getattr(getattr(model, "reasoning_parser", None), "reasoning_content", None)
                if applied is not desired or actual is not desired:
                    raise RuntimeError("The engine did not apply reasoning_content to its parser")
                self._meta["reasoning_content"] = applied
                return {
                    "applied": True,
                    "weights_reused": True,
                    "model_config": {"reasoning_content": applied},
                }
            finally:
                self._reconfiguring = False
                self._cond.notify_all()

    def unload_model(self) -> Dict[str, Any]:
        timer = _StageTimer()
        with self._lifecycle_lock:
            with self._cond:
                self._quarantined = True
            # Until stop succeeds, both the runtime and the model remain owned.
            self._realtime.stop()
            with self._cond:
                while self._active_calls or self._active_realtime:
                    self._cond.wait()
                t0 = time.perf_counter()
            timer.mark("drain_ms")
            self._close_batch_loop()
            with self._cond:
                self._model = None
                self._meta = {}
            timer.mark("release_ms")
            gc.collect()
            timer.mark("gc_ms")
            try:
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None and torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
                    torch_mod.cuda.ipc_collect()
            except Exception:
                pass
            with self._cond:
                self._quarantined = False
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            timer.mark("cuda_cleanup_ms")
            return {"status": "unloaded", "unload_inner_ms": elapsed_ms, "_xf_timing": timer.values}
