"""Targeted single-engine, single-family LLM registration for worker subprocesses.

4.3 keeps the upstream metadata loader and builds the requested engine table.
4.2 filters the catalog before merging timestamped entries and custom models.
"""

from __future__ import annotations

import importlib
import json
import os
import warnings
from typing import Any, Callable, List, Optional


_LLM_ENGINE_SPECS = {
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


def _resolve_canonical_engine(model_engine: str) -> Optional[str]:
    low = model_engine.lower()
    for canonical in _LLM_ENGINE_SPECS:
        if canonical.lower() == low:
            return canonical
    return None


def _parse_matching_families_from_records(
    records: List[dict],
    model_name: str,
    *,
    is_builtin: bool,
    llm_family_cls: Any,
    flatten_quantizations: Any,
    family_identity_key: Any,
) -> List[Any]:
    out: List[Any] = []
    seen = set()
    for raw_obj in records:
        if not isinstance(raw_obj, dict) or raw_obj.get("model_name") != model_name:
            continue
        obj = dict(raw_obj)
        flattened = []
        for spec in obj.get("model_specs", []):
            flattened.extend(flatten_quantizations(spec))
        obj["model_specs"] = flattened
        fam = llm_family_cls.parse_obj(obj)
        if is_builtin:
            fam.is_builtin = True
        key = family_identity_key(fam)
        if key not in seen:
            seen.add(key)
            out.append(fam)
    return out


def _parse_matching_families_from_file(
    fpath: str,
    model_name: str,
    *,
    is_builtin: bool,
    llm_family_cls: Any,
    flatten_quantizations: Any,
    family_identity_key: Any,
) -> List[Any]:
    with open(fpath, "r", encoding="utf-8") as fh:
        parsed = json.load(fh)
    items = parsed if isinstance(parsed, list) else [parsed]
    return _parse_matching_families_from_records(
        items,
        model_name,
        is_builtin=is_builtin,
        llm_family_cls=llm_family_cls,
        flatten_quantizations=flatten_quantizations,
        family_identity_key=family_identity_key,
    )


def _load_matching_builtin_families(
    llm_pkg: Any,
    model_name: str,
    *,
    llm_family_cls: Any,
    flatten_quantizations: Any,
    family_identity_key: Any,
) -> List[Any]:
    models_dir = os.path.join(os.path.dirname(os.path.abspath(llm_pkg.__file__)), "models")
    if not os.path.isdir(models_dir):
        return []

    # Bundled v4.2.0 families have one JSON file per name. Treat launch names as
    # file names only when they cannot select a path outside the catalog.
    direct = None
    if model_name and not any(separator in model_name for separator in ("/", "\\", ":", "\0")):
        direct = os.path.join(models_dir, f"{model_name}.json")
        if os.path.isfile(direct):
            matches = _parse_matching_families_from_file(
                direct,
                model_name,
                is_builtin=True,
                llm_family_cls=llm_family_cls,
                flatten_quantizations=flatten_quantizations,
                family_identity_key=family_identity_key,
            )
            if matches:
                return matches

    candidate_files: List[str] = []
    needle = f'"{model_name}"'
    for fname in sorted(os.listdir(models_dir)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(models_dir, fname)
        if fpath == direct:
            continue
        try:
            with open(fpath, "r", encoding="utf-8") as fh:
                raw = fh.read()
            if needle in raw:
                candidate_files.append(fpath)
        except OSError:
            continue

    results: List[Any] = []
    seen = set()
    for fpath in candidate_files:
        for fam in _parse_matching_families_from_file(
            fpath,
            model_name,
            is_builtin=True,
            llm_family_cls=llm_family_cls,
            flatten_quantizations=flatten_quantizations,
            family_identity_key=family_identity_key,
        ):
            key = family_identity_key(fam)
            if key not in seen:
                seen.add(key)
                results.append(fam)
    return results


def _load_matching_downloaded_families(
    llm_pkg: Any,
    model_name: str,
    *,
    llm_family_cls: Any,
    flatten_quantizations: Any,
    family_identity_key: Any,
) -> Optional[List[Any]]:
    import xinference.constants as xf_const  # type: ignore

    json_path = os.path.join(
        xf_const.XINFERENCE_MODEL_DIR, "v2", "builtin", "llm", "llm_models.json"
    )
    if not os.path.exists(json_path):
        return None
    records = llm_pkg.load_model_catalog(json_path)
    return _parse_matching_families_from_records(
        records,
        model_name,
        is_builtin=False,
        llm_family_cls=llm_family_cls,
        flatten_quantizations=flatten_quantizations,
        family_identity_key=family_identity_key,
    )


def _register_worker_43(
    model_name: str, canonical_engine: str, mark: Optional[Callable[[str], None]]
) -> bool:
    """A single-model adapter owns this registry; never use it for discovery."""
    from .worker_type_imports import install_worker_types_finder

    install_worker_types_finder()
    if canonical_engine == "llama.cpp":
        from .llama_imports import llama_imports
        with llama_imports():
            llm = importlib.import_module("xinference.model.llm")
    else:
        llm = importlib.import_module("xinference.model.llm")
    if mark:
        mark("llm_import_ms")
    # WARM keeps this dedicated worker and its completed 4.3 registration.
    # Never infer ownership from a non-empty engine table alone.
    if (
        getattr(llm, "_xf_worker_registration", None) == (model_name, canonical_engine)
        and set(llm.SUPPORTED_ENGINES) == {canonical_engine}
        and model_name in llm.LLM_ENGINES
    ):
        if mark:
            mark("registry_reuse_ms")
        return True
    if llm.SUPPORTED_ENGINES or not callable(getattr(llm, "_ensure_model_metadata", None)):
        return False

    module, names, attr = _LLM_ENGINE_SPECS[canonical_engine]
    engine = importlib.import_module(module)
    classes = getattr(llm, attr)
    llm.extend_classes_once(classes, [getattr(engine, name) for name in names])
    llm.SUPPORTED_ENGINES[canonical_engine] = classes

    # 4.3 owns the refresh lock, trust flags, catalog precedence, custom
    # registration, inherited templates and auxiliary model metadata.
    if mark:
        mark("engine_import_ms")
    from .llm_catalog_keys import refresh_worker_metadata
    refresh_worker_metadata(llm)
    if mark:
        mark("metadata_ms")
    families = [*llm.BUILTIN_LLM_FAMILIES, *llm.get_user_defined_llm_families()]
    engines = {}
    versions = {}
    for family in families:
        if family.model_name == model_name:
            llm.generate_engine_config_by_model_family(family, engines)
            versions.update(llm.generate_llm_version_info(family))
    if model_name not in engines:
        # Restore a pristine engine table for upstream registration order.
        llm.SUPPORTED_ENGINES.pop(canonical_engine, None)
        return False

    # Keep an empty per-family entry: upstream virtualenv resolution needs
    # that key even for engines that are only installable in the child.
    llm.LLM_ENGINES.clear()
    llm.LLM_ENGINES.update(engines)
    llm.LLM_VERSION_INFOS.clear()
    llm.LLM_VERSION_INFOS.update(versions)
    llm._xf_worker_registration = (model_name, canonical_engine)
    return True


def register_single_llm_engine_and_family(
    model_name: Optional[str], model_engine: Optional[str], *, model_worker: bool = False,
    mark: Optional[Callable[[str], None]] = None,
) -> bool:
    """Register ONLY the requested LLM engine and target `model_name` family.

    On 4.3 only model workers opt in; the upstream metadata loader owns merging.
    On 4.2 mirror upstream `xinference.model.llm._install()`:
    1. Load built-in candidates matching `model_name` (`is_builtin = True`).
    2. If `has_downloaded_models()` is true, load matching downloaded catalog entries
       (`is_builtin = False`), stable-sort `builtins + downloaded` by `updated_at`
       descending (keeping vetted built-in on exact timestamp ties), and deduplicate by
       `model_name`. If loading downloaded catalog fails, warn and retain built-ins.
    3. Load user-defined custom LLM models (`register_custom_model()`).
    4. Populate `BUILTIN_LLM_FAMILIES`, metadata tables, and `LLM_ENGINES` for the
       requested engine and matched families.
    5. Return False to fall back to full `register_builtin_model()` if neither built-in,
       downloaded, nor custom families match, or if the engine is not in the built-in map.
    """
    if not model_name or not model_engine:
        return False

    # 4.3 owns metadata initialization, catalog priority and refresh locking.
    # Replaying the 4.2 merge here would skip those rules.
    from xinference import __version__

    if __version__ != "4.2.0" and not (model_worker and __version__ == "4.3.0"):
        return False

    canonical_engine = _resolve_canonical_engine(model_engine)
    if canonical_engine is None:
        return False

    from xinference.engine_hooks import (  # type: ignore
        MODEL_TYPE_LLM,
        _ENGINE_REGISTRATION_HOOKS,
    )

    # Distribution-registered LLM engine hooks can alter engine class priority/tables;
    # fall back to full `register_builtin_model()` when any LLM hook is registered.
    if _ENGINE_REGISTRATION_HOOKS.get(MODEL_TYPE_LLM):
        return False

    if __version__ == "4.3.0":
        return _register_worker_43(model_name, canonical_engine, mark)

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

    eng_mod_name, cls_names, list_attr = _LLM_ENGINE_SPECS[canonical_engine]
    eng_mod = importlib.import_module(eng_mod_name)
    classes = [getattr(eng_mod, c) for c in cls_names]
    target_class_list = getattr(llm_pkg, list_attr)
    extend_classes_once(target_class_list, classes)
    SUPPORTED_ENGINES[canonical_engine] = target_class_list

    # 1. Built-in candidates for `model_name`
    freshly_loaded_builtins = _load_matching_builtin_families(
        llm_pkg,
        model_name,
        llm_family_cls=LLMFamilyV2,
        flatten_quantizations=flatten_quantizations,
        family_identity_key=family_identity_key,
    )

    # 2. Merge with downloaded built-in catalog using upstream's exact timestamp rule
    merged_builtins = freshly_loaded_builtins
    if llm_pkg.has_downloaded_models():
        try:
            downloaded_models = _load_matching_downloaded_families(
                llm_pkg,
                model_name,
                llm_family_cls=LLMFamilyV2,
                flatten_quantizations=flatten_quantizations,
                family_identity_key=family_identity_key,
            )
            if downloaded_models is not None:
                all_models = freshly_loaded_builtins + downloaded_models
                all_models.sort(key=lambda x: x.updated_at, reverse=True)
                seen_names = set()
                merged_builtins = []
                for model in all_models:
                    if model.model_name not in seen_names:
                        seen_names.add(model.model_name)
                        merged_builtins.append(model)
        except Exception as exc:
            warnings.warn(f"Failed to load downloaded llm models: {exc}")
            merged_builtins = freshly_loaded_builtins

    BUILTIN_LLM_FAMILIES[:] = [f for f in BUILTIN_LLM_FAMILIES if f.model_name != model_name]
    BUILTIN_LLM_FAMILIES.extend(merged_builtins)
    for fam in merged_builtins:
        llm_pkg._register_model_family_metadata(fam)

    # 3. Custom models (always loaded; `match_llm` checks BUILTIN_LLM_FAMILIES + user_defined)
    llm_pkg.register_custom_model()
    custom_matched = [
        f for f in llm_pkg.get_user_defined_llm_families() if f.model_name == model_name
    ]

    active_matched = [*merged_builtins, *custom_matched]
    if not active_matched:
        return False

    LLM_ENGINES.pop(model_name, None)
    for fam in active_matched:
        llm_pkg.generate_engine_config_by_model_family(fam, LLM_ENGINES)
    return True
