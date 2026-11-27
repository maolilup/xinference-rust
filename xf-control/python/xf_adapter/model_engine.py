"""Thin non-Xoscar model adapter for v4.2.0 model instantiation & lifecycle.

Imports ONLY the single requested modality (`audio` / `LLM` / `embedding` / `rerank` / `image`)
instead of `xinference.model.core.create_model_instance`, avoiding eager cross-modality imports.
Uses a reader/writer lifecycle guard so `unload_model()` waits for all active inference calls
to exit cleanly while allowing concurrent multiplexed calls when `max_in_flight > 1`.
"""

from __future__ import annotations

import contextlib
import gc
import importlib
import os
import sys
import threading
import time
import types
from typing import Any, Dict, Iterator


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
    if cache_override:
        import xinference.constants as _xf_const  # type: ignore

        _xf_const.XINFERENCE_CACHE_DIR = cache_override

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

    from xinference.model.cache_manager import CacheManager  # type: ignore

    _wrap_cache_method_two_tier(CacheManager)


def _register_single_llm_engine_and_family(
    model_name: str | None, model_engine: str | None
) -> bool:
    """Fast-path LLM registration for single-model worker processes.

    Avoids importing all 6 heavy LLM engines (vLLM/SGLang/Transformers/MLX/TRT-LLM/llama.cpp)
    and parsing/matching ~300 unrelated LLM catalog JSONs on every model launch.
    Returns True if the target engine and model family were registered cleanly; returns False
    to fall back to full `xinference.model.llm.register_builtin_model()`.
    """
    if not model_name or not model_engine:
        return False

    engine_key_map = {
        "llama.cpp": ("xinference.model.llm.llama_cpp.core", ["XllamaCppModel"], "LLAMA_CLASSES"),
        "Transformers": (
            "xinference.model.llm.transformers.core",
            ["PytorchChatModel", "PytorchModel"],
            "TRANSFORMERS_CLASSES",
        ),
        "vLLM": (
            "xinference.model.llm.vllm.core",
            ["VLLMModel", "VLLMChatModel", "VLLMMultiModel"],
            "VLLM_CLASSES",
        ),
        "SGLang": (
            "xinference.model.llm.sglang.core",
            ["SGLANGModel", "SGLANGChatModel", "SGLANGVisionModel"],
            "SGLANG_CLASSES",
        ),
        "MLX": (
            "xinference.model.llm.mlx.core",
            ["MLXModel", "MLXChatModel", "MLXVisionModel"],
            "MLX_CLASSES",
        ),
        "TRT-LLM": ("xinference.model.llm.trt_llm.core", ["TRTLLMModel"], "TRTLLM_CLASSES"),
    }
    # Match case-insensitively to canonical engine key
    canonical_engine = None
    for k in engine_key_map:
        if k.lower() == model_engine.lower():
            canonical_engine = k
            break
    if canonical_engine is None:
        return False

    import json
    import xinference.model.llm as llm_pkg  # type: ignore
    from xinference.model.llm.llm_family import (  # type: ignore
        BUILTIN_LLM_FAMILIES,
        LLM_ENGINES,
        SUPPORTED_ENGINES,
        LLMFamilyV2,
    )
    from xinference.model.utils import (  # type: ignore
        extend_classes_once,
        family_identity_key,
        flatten_quantizations,
    )

    eng_mod_name, cls_names, list_attr = engine_key_map[canonical_engine]
    eng_mod = importlib.import_module(eng_mod_name)
    classes = [getattr(eng_mod, c) for c in cls_names]
    target_class_list = getattr(llm_pkg, list_attr)
    extend_classes_once(target_class_list, classes)
    SUPPORTED_ENGINES[canonical_engine] = target_class_list

    # 1. Load custom models first (usually 0-5 JSON files)
    llm_pkg.register_custom_model()
    custom_families = list(llm_pkg.get_user_defined_llm_families())
    matched_families = [f for f in custom_families if f.model_name == model_name]

    # 2. Locate only the matching built-in JSON file(s) under `xinference/model/llm/models`
    if not matched_families:
        models_dir = os.path.join(os.path.dirname(os.path.abspath(llm_pkg.__file__)), "models")
        candidate_files = []
        direct = os.path.join(models_dir, f"{model_name}.json")
        if os.path.isfile(direct):
            candidate_files.append(direct)
        elif os.path.isdir(models_dir):
            # Lightweight scan: only parse JSON files whose filename or raw text mentions model_name
            needle = f'"{model_name}"'
            for fname in os.listdir(models_dir):
                if not fname.endswith(".json"):
                    continue
                fpath = os.path.join(models_dir, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as fh:
                        raw = fh.read()
                    if needle in raw:
                        candidate_files.append(fpath)
                except OSError:
                    continue

        seen = {family_identity_key(f) for f in BUILTIN_LLM_FAMILIES}
        for fpath in candidate_files:
            with open(fpath, "r", encoding="utf-8") as fh:
                parsed = json.load(fh)
            items = parsed if isinstance(parsed, list) else [parsed]
            for obj in items:
                if not isinstance(obj, dict) or obj.get("model_name") != model_name:
                    continue
                flattened = []
                for spec in obj.get("model_specs", []):
                    flattened.extend(flatten_quantizations(spec))
                obj["model_specs"] = flattened
                fam = LLMFamilyV2.parse_obj(obj)
                fam.is_builtin = True
                key = family_identity_key(fam)
                if key not in seen:
                    BUILTIN_LLM_FAMILIES.append(fam)
                    seen.add(key)
                llm_pkg._register_model_family_metadata(fam)
                matched_families.append(fam)

    if not matched_families:
        return False

    for fam in matched_families:
        llm_pkg.generate_engine_config_by_model_family(fam, LLM_ENGINES)
    return True


def _ensure_builtin_registered(
    model_type: str,
    model_name: str | None = None,
    model_engine: str | None = None,
) -> None:
    _install_lazy_model_pkg_shim()
    if model_type == "LLM" and _register_single_llm_engine_and_family(model_name, model_engine):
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
    mod = importlib.import_module(mod_name)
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
    model_engine = params.get("model_engine")
    model_format = params.get("model_format")
    model_size = params.get("model_size_in_billions")
    quantization = params.get("quantization")
    download_hub = params.get("download_hub")
    model_path = params.get("model_path")
    extra_kwargs = dict(params.get("kwargs") or {})

    resolved_hub = resolve_download_hub(download_hub, model_path)
    if model_type != "LLM":
        extra_kwargs.pop("enable_thinking", None)

    if model_type == "audio":
        from xinference.model.audio.core import create_audio_model_instance  # type: ignore

        extra_kwargs.pop("trust_remote_code", None)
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

        if model_engine and model_engine.lower() != "vllm":
            extra_kwargs.pop("trust_remote_code", None)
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

        extra_kwargs.pop("trust_remote_code", None)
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

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._model: Any = None
        self._meta: Dict[str, Any] = {}
        self._active_calls: int = 0
        self._unloading: bool = False

    def load_model(self, params: Dict[str, Any]) -> Dict[str, Any]:
        with self._cond:
            if self._model is not None:
                raise RuntimeError("A model is already loaded in this adapter process")
            if self._unloading:
                raise RuntimeError("Adapter is currently unloading")
            t0 = time.perf_counter()
            _ensure_builtin_registered(
                params["model_type"],
                model_name=params.get("model_name"),
                model_engine=params.get("model_engine"),
            )
            t1 = time.perf_counter()
            created = _create_single_modality_instance(params)
            t2 = time.perf_counter()
            model = created[0] if isinstance(created, tuple) else created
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

            model_spec = getattr(model, "model_spec", None)
            abilities = list(getattr(model_spec, "model_ability", []) or [])
            ctx_len = getattr(model_spec, "context_length", None)

            self._model = model
            self._meta = {
                "model_uid": params["model_uid"],
                "model_type": params["model_type"],
                "model_name": params["model_name"],
                "model_engine": params.get("model_engine"),
                "model_class": type(model).__name__,
                "model_ability": abilities,
                "context_length": ctx_len,
                "device": str(device_str) if device_str is not None else None,
                "register_ms": round((t1 - t0) * 1000.0, 2),
                "create_ms": round((t2 - t1) * 1000.0, 2),
                "model_load_ms": round((t3 - t2) * 1000.0, 2),
                "load_elapsed_ms": round((t3 - t0) * 1000.0, 2),
                "cuda_allocated_mib": cuda_allocated_mib,
            }
            return {"status": "loaded", **self._meta}

    @contextlib.contextmanager
    def using_model(self) -> Iterator[Any]:
        with self._cond:
            if self._unloading:
                raise RuntimeError("Model is unloading")
            if self._model is None:
                raise RuntimeError("No model loaded")
            self._active_calls += 1
            model = self._model
        try:
            yield model
        finally:
            with self._cond:
                self._active_calls -= 1
                if self._active_calls == 0:
                    self._cond.notify_all()

    def transcribe(self, params: Dict[str, Any], audio_bytes: bytes) -> Any:
        with self.using_model() as model:
            kwargs = dict(params.get("kwargs") or {})
            return model.transcriptions(audio_bytes, **kwargs)

    def unload_model(self) -> Dict[str, Any]:
        with self._cond:
            self._unloading = True
            while self._active_calls > 0:
                self._cond.wait(timeout=0.05)
            t0 = time.perf_counter()
            self._model = None
            self._meta = {}
            self._unloading = False
            gc.collect()
            try:
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None and torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
                    torch_mod.cuda.ipc_collect()
            except Exception:
                pass
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {"status": "unloaded", "unload_inner_ms": elapsed_ms}
