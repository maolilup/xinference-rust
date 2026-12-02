"""First-launch isolated Python virtualenv provisioner using upstream v4.2.0 specs.

Invoked strictly inside an instance-owned writable `<home>/virtualenv/v4/...` target
directory by Rust `VenvProvisioner`. Never writes `_xinference_parent.pth` and excludes
base-ABI `torch`/`torchvision` so GPU wheels in `XF_ABI_SITE_PACKAGES` stay authoritative.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from .bootstrap_env import initialize_venv_and_abi
from .model_engine import _ensure_builtin_registered, _install_lazy_model_pkg_shim
from .worker_diagnostics import classify_failure, report

_PROTECTED_ABI_PKGS = frozenset({"torch", "torchvision"})
_UV_SOURCE_ENV = (
    "UV_INDEX", "UV_DEFAULT_INDEX", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL",
    "UV_NO_INDEX", "UV_FIND_LINKS", "UV_CONFIG_FILE", "UV_TORCH_BACKEND",
)


def _resolve_model_family(payload: Dict[str, Any]) -> Any:
    from xinference.model.utils import resolve_download_hub  # type: ignore

    model_type = payload["model_type"]
    model_name = payload["model_name"]
    model_engine = payload.get("model_engine")
    model_format = payload.get("model_format")
    model_size = payload.get("model_size_in_billions")
    quantization = payload.get("quantization")
    download_hub = resolve_download_hub(payload.get("download_hub"), payload.get("model_path"))

    _ensure_builtin_registered(model_type, model_name=model_name, model_engine=model_engine)

    if model_type == "LLM":
        from xinference.model.llm.llm_family import match_llm  # type: ignore

        return match_llm(
            model_name,
            model_format,
            model_size,
            quantization,
            download_hub=download_hub,
        )
    if model_type == "embedding":
        from xinference.model.embedding.core import match_embedding  # type: ignore

        return match_embedding(model_name, model_format, quantization, download_hub)
    if model_type == "rerank":
        from xinference.model.rerank.core import match_rerank  # type: ignore

        return match_rerank(model_name, model_format, quantization, download_hub)
    if model_type == "audio":
        from xinference.model.audio.core import match_audio  # type: ignore

        return match_audio(
            model_name,
            download_hub=download_hub,
            model_engine=model_engine,
            quantization=quantization,
        )
    if model_type == "image":
        from xinference.model.image.core import match_diffusion  # type: ignore

        return match_diffusion(model_name, download_hub=download_hub)
    if model_type == "video":
        from xinference.model.video.core import match_diffusion  # type: ignore

        return match_diffusion(model_name, download_hub=download_hub)
    if model_type == "world":
        from xinference.model.world.core import match_world_model  # type: ignore

        return match_world_model(model_name, download_hub=download_hub)
    if model_type == "flexible":
        from xinference.model.flexible.core import match_flexible_model  # type: ignore

        return match_flexible_model(model_name)
    return None


def _abi_pkg_version(dist_name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _detect_cuda_version() -> Optional[str]:
    ver = _abi_pkg_version("torch")
    if ver and "+cu" in ver:
        suffix = ver.split("+cu", 1)[1]
        digits = "".join(ch for ch in suffix if ch.isdigit())
        if len(digits) >= 3:
            return f"{digits[:-1]}.{digits[-1]}"
    return None


def _resolve_image_engine(payload: Dict[str, Any]) -> str:
    from xinference.model.image.core import resolve_image_model_engine  # type: ignore

    requested = payload.get("model_engine") or None
    return resolve_image_model_engine(
        payload["model_name"],
        requested,
        payload.get("model_format"),
        payload.get("gguf_quantization"),
        payload.get("gguf_model_path"),
    ) or requested or "diffusers"


def _resolve_packages_from_v420(payload: Dict[str, Any]) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Return `(install_specs, exclude_pkgs, constraint_specs, source_options)`."""
    from xinference.core.utils import filter_virtualenv_packages_by_markers  # type: ignore
    from xinference.core.virtual_env_manager import (  # type: ignore
        PYTORCH_CUDA_WHEEL_URLS,
        build_uv_source_options,
        ensure_system_torch_pin,
        expand_engine_dependency_placeholders,
        get_engine_model_format_virtualenv_packages,
        get_engine_virtualenv_extra_index_urls,
        get_engine_virtualenv_index_strategy,
    )

    model_engine = payload.get("model_engine")
    model_format = payload.get("model_format")
    family = _resolve_model_family(payload)
    if str(payload.get("model_type", "")).lower() == "image":
        model_engine = _resolve_image_engine(payload)

    raw_packages: List[str] = list(
        get_engine_model_format_virtualenv_packages(model_engine, model_format)
    )
    family_venv = getattr(family, "virtualenv", None) if family is not None else None
    family_pkgs = getattr(family_venv, "packages", None) if family_venv is not None else None
    if family_pkgs:
        raw_packages.extend(list(family_pkgs))
    elif model_engine:
        raw_packages.append(f"#{model_engine.lower().replace('-', '_').replace('.', '_')}_dependencies#")

    extra_packages = payload.get("extra_packages") or []
    raw_packages.extend(str(p) for p in extra_packages if str(p).strip())

    cuda_version = _detect_cuda_version()
    # Filter engine/cuda markers first so wrong-engine dependency placeholders are dropped,
    # then expand #<engine>_dependencies#, then filter any nested platform/cuda markers.
    filtered = filter_virtualenv_packages_by_markers(raw_packages, model_engine, cuda_version)
    expanded = expand_engine_dependency_placeholders(filtered, model_engine)
    active = filter_virtualenv_packages_by_markers(expanded, model_engine, cuda_version)
    active = ensure_system_torch_pin(active)

    excludes: List[str] = sorted(_PROTECTED_ABI_PKGS)
    constraints: List[str] = []
    install_specs: List[str] = []
    seen_specs: set[str] = set()

    for pkg in active:
        head = pkg.split(";", 1)[0].strip()
        if head.startswith("#system_") and head.endswith("#"):
            sys_name = head[len("#system_") : -1].lower()
            if sys_name in _PROTECTED_ABI_PKGS:
                continue
            abi_ver = _abi_pkg_version(sys_name)
            if abi_ver:
                if sys_name == "numpy":
                    constraints.append(f"numpy=={abi_ver}")
                else:
                    spec = f"{sys_name}=={abi_ver}"
                    if spec not in seen_specs:
                        seen_specs.add(spec)
                        install_specs.append(spec)
            continue

        norm_name = head.split("[", 1)[0].split("=", 1)[0].split("<", 1)[0].split(">", 1)[0].strip().lower()
        if norm_name in _PROTECTED_ABI_PKGS:
            continue
        if pkg not in seen_specs:
            seen_specs.add(pkg)
            install_specs.append(pkg)

    # Pin numpy if present in ABI base so compiled extensions stay ABI-compatible
    numpy_ver = _abi_pkg_version("numpy")
    if numpy_ver and not any(c.startswith("numpy==") for c in constraints):
        constraints.append(f"numpy=={numpy_ver}")

    conf: Dict[str, Any] = {
        "index_url": payload.get("index_url") or (getattr(family_venv, "index_url", None) if family_venv else None),
        "extra_index_url": payload.get("extra_index_urls")
        or (getattr(family_venv, "extra_index_url", None) if family_venv else None)
        or get_engine_virtualenv_extra_index_urls(model_engine),
        "find_links": payload.get("find_links")
        or (getattr(family_venv, "find_links", None) if family_venv else None),
        "index_strategy": get_engine_virtualenv_index_strategy(model_engine) or "first-index",
    }
    source_options = build_uv_source_options(conf, allow_public_install=True)
    torch_backend = (_abi_pkg_version("torch") or "").partition("+")[2]
    if (
        torch_backend in PYTORCH_CUDA_WHEEL_URLS
        and not any(conf[key] for key in ("index_url", "extra_index_url", "find_links"))
        and not any(os.environ.get(key) for key in _UV_SOURCE_ENV)
    ):
        # Keep NumPy and other PyPI packages on their normal indexes. uv applies
        # this backend only to PyTorch ecosystem packages such as torchaudio.
        source_options.extend(["--torch-backend", torch_backend])
    return install_specs, excludes, constraints, source_options


def _run_uv(command: List[str], operation: str) -> None:
    report(operation, "started")
    try:
        # Rust owns both pipes and drains them as uv runs. Keep its output out of
        # Python exceptions, and never accumulate a complete uv transcript in memory.
        result = subprocess.run(command)
    except OSError:
        report(operation, "failed", "uv_start")
        raise RuntimeError(f"{operation} could not start") from None
    if result.returncode:
        report(operation, "failed", "uv_exit", result.returncode)
        raise RuntimeError(f"{operation} failed (rc={result.returncode})")
    report(operation, "succeeded", exit_code=0)


def _provision(payload: Dict[str, Any]) -> Dict[str, Any]:
    target_dir = os.path.abspath(payload["target_dir"])
    base_python = os.path.abspath(payload["base_python"])
    uv_bin = payload.get("uv_bin") or "uv"

    if os.path.exists(target_dir) and os.listdir(target_dir):
        raise RuntimeError(f"Target virtualenv directory already exists and is non-empty: {target_dir}")

    install_specs, excludes, constraints, source_options = _resolve_packages_from_v420(payload)
    os.makedirs(os.path.dirname(target_dir), exist_ok=True)

    created = False
    try:
        _run_uv(
            [uv_bin, "venv", "--python", base_python, target_dir],
            "uv_venv",
        )
        created = True
        venv_python = os.path.join(target_dir, "Scripts", "python.exe")
        if install_specs:
            with tempfile.TemporaryDirectory() as tmpd:
                excl_file = os.path.join(tmpd, "excludes.txt")
                with open(excl_file, "w", encoding="utf-8") as f:
                    for item in excludes:
                        f.write(f"{item}\n")
                cmd = [
                    uv_bin,
                    "pip",
                    "install",
                    "--python",
                    venv_python,
                    "--excludes",
                    excl_file,
                ]
                if constraints:
                    c_file = os.path.join(tmpd, "constraints.txt")
                    with open(c_file, "w", encoding="utf-8") as f:
                        for item in constraints:
                            f.write(f"{item}\n")
                    cmd.extend(["--constraints", c_file])
                cmd.extend(source_options)
                cmd.extend(install_specs)
                _run_uv(cmd, "uv_install")

        sp = os.path.join(target_dir, "Lib", "site-packages")
        if os.path.isdir(sp):
            shadow_torch = [
                fn
                for fn in os.listdir(sp)
                if fn.lower() in ("torch", "torchvision")
                or fn.lower().startswith(("torch-", "torchvision-"))
            ]
            if shadow_torch:
                raise RuntimeError(
                    f"Forbidden ABI-base torch/torchvision installed inside child venv: {shadow_torch}"
                )

        return {
            "status": "ok",
            "target_dir": target_dir,
            "venv_python": venv_python,
            "installed_specs": install_specs,
            "excluded_abi_pkgs": excludes,
            "constraints": constraints,
        }
    except Exception:
        if created and os.path.isdir(target_dir):
            shutil.rmtree(target_dir, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Provision isolated v4 model virtualenv")
    parser.add_argument("--payload-json", required=True)
    parser.add_argument("--resolve-image-engine", action="store_true")
    args = parser.parse_args()

    stage = "image_engine" if args.resolve_image_engine else "venv_provision"
    report(stage, "started")
    try:
        initialize_venv_and_abi()
        _install_lazy_model_pkg_shim()
        payload = json.loads(args.payload_json)
        if args.resolve_image_engine:
            _ensure_builtin_registered("image", model_name=payload["model_name"])
            res = {"model_engine": _resolve_image_engine(payload)}
        else:
            res = _provision(payload)
        print(json.dumps(res, ensure_ascii=False), flush=True)
        report(stage, "succeeded")
        return 0
    except Exception as exc:
        report(stage, "failed", classify_failure(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
