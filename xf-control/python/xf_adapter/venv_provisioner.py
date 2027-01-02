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
import sys
import tempfile
from contextlib import redirect_stdout
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

from .bootstrap_env import initialize_venv_and_abi
from .llm_plan_catalog import can_use_engine_defaults, engine_placeholder
from . import dependency_plan, gguf_dependencies, llama_cuda
from .model_engine import _ensure_builtin_registered, _install_lazy_model_pkg_shim
from .multimodal_engine import normalize_model_engine, resolve_multimodal_engine
from .worker_diagnostics import classify_failure, report

_PROTECTED_ABI_PKGS = frozenset({"torch", "torchvision"})
_BUILD_BOOTSTRAP_PACKAGES = ("setuptools", "wheel", "packaging")
_NO_BUILD_ISOLATION = "--no-build-isolation"
_UV_SOURCE_ENV = (
    "UV_INDEX", "UV_DEFAULT_INDEX", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL",
    "UV_NO_INDEX", "UV_FIND_LINKS", "UV_CONFIG_FILE", "UV_TORCH_BACKEND",
)


def _resolve_model_family(payload: Dict[str, Any]) -> Any:
    from xinference.model.utils import resolve_download_hub  # type: ignore

    model_type = payload["model_type"]
    model_name = payload["model_name"]
    model_engine = normalize_model_engine(model_type, payload.get("model_engine"))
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
            model_engine=resolve_multimodal_engine(payload),
            quantization=quantization,
        )
    if model_type in {"image", "video", "world"}:
        from .multimodal_engine import resolve_visual_family

        return resolve_visual_family(payload, download_hub)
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


def _resolve_packages_from_v420(payload: Dict[str, Any]) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Return `(install_specs, exclude_pkgs, constraint_specs, install_options)`."""
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name
    from xinference.core.utils import (  # type: ignore
        filter_virtualenv_packages_by_markers,
        merge_virtual_env_packages,
    )
    from xinference.core.virtual_env_manager import (  # type: ignore
        PYTORCH_CUDA_WHEEL_URLS,
        build_uv_source_options,
        ensure_system_torch_pin,
        expand_engine_dependency_placeholders,
        get_engine_model_format_virtualenv_packages,
        get_engine_virtualenv_extra_index_urls,
        get_engine_virtualenv_index_strategy,
    )

    model_format = payload.get("model_format")
    cuda_version = _detect_cuda_version()
    family = None
    if not can_use_engine_defaults(payload, cuda_version, filter_virtualenv_packages_by_markers):
        family = _resolve_model_family(payload)
    if payload["model_type"] in {"image", "audio", "video", "world"}:
        model_engine = resolve_multimodal_engine(payload)
    else:
        model_engine = payload.get("model_engine")

    raw_packages: List[str] = list(
        get_engine_model_format_virtualenv_packages(model_engine, model_format)
    )
    family_venv = getattr(family, "virtualenv", None) if family is not None else None
    family_pkgs = getattr(family_venv, "packages", None) if family_venv is not None else None
    if family_pkgs:
        raw_packages.extend(list(family_pkgs))
    elif model_engine:
        raw_packages.append(engine_placeholder(model_engine))

    filtered = filter_virtualenv_packages_by_markers(raw_packages, model_engine, cuda_version)
    expanded = expand_engine_dependency_placeholders(filtered, model_engine)
    family_packages = filter_virtualenv_packages_by_markers(expanded, model_engine, cuda_version)
    extra_packages = [str(p) for p in payload.get("extra_packages") or [] if str(p).strip()]
    extra_packages = filter_virtualenv_packages_by_markers(extra_packages, model_engine, cuda_version)

    def active_name(spec: str) -> Optional[str]:
        try:
            requirement = Requirement(spec)
        except InvalidRequirement:
            if not spec.startswith("git+"):
                return None
            # Older catalog entries use pip's bare Git URL form. Infer only
            # the two runtime package names involved in joint resolution.
            try:
                source = urlsplit(spec.split(maxsplit=1)[0])
                fragment = parse_qs(source.fragment, keep_blank_values=True)
                path = source.path.partition("@")[0].rstrip("/")
                repository = path.rsplit("/", 1)[-1].lower().removesuffix(".git")
                if "subdirectory" in fragment and "egg" not in fragment:
                    return None
                name = canonicalize_name(fragment.get("egg", [repository])[0])
                if name not in {"diffusers", "transformers"}:
                    return None
                requirement = Requirement(f"{name} @ {spec}")
            except ValueError:
                return None
        if requirement.marker is None or requirement.marker.evaluate():
            return canonicalize_name(requirement.name)
        return None

    def system_name(spec: str) -> Optional[str]:
        head = spec.partition(";")[0].strip()
        if head.startswith("#system_") and head.endswith("#"):
            return canonicalize_name(head[len("#system_") : -1])
        return None

    # Resolve engine/CUDA markers before v4.2.0's name-based merge. Once
    # conditional system entries are active, an explicit family requirement
    # takes precedence over its host version preference.
    family_names = {name for pkg in family_packages if (name := active_name(pkg)) is not None}
    family_packages = [pkg for pkg in family_packages if system_name(pkg) not in family_names]
    active = ensure_system_torch_pin(merge_virtual_env_packages(family_packages, extra_packages))
    packages = [(package, active_name(package)) for package in active]
    explicit_names = {name for _, name in packages if name is not None}
    excludes: List[str] = sorted(_PROTECTED_ABI_PKGS)
    constraints: List[str] = []
    # v4.2.0 imports estimate_gpu_layers at launch, absent in 2026.12.13499.
    from xinference import __version__ as xf_version
    if xf_version == "4.2.0" and sys.platform == "win32" and "xllamacpp" in explicit_names and not any(
        active_name(spec) == "xllamacpp" for spec in extra_packages
    ):
        constraints.append("xllamacpp==2026.10.11549")
    install_specs: List[str] = []

    for pkg, name in packages:
        sys_name = system_name(pkg)
        if sys_name is not None:
            if sys_name in _PROTECTED_ABI_PKGS or sys_name in explicit_names:
                continue
            _, separator, marker = pkg.partition(";")
            if separator and active_name(f"{sys_name};{marker}") is None:
                continue
            abi_ver = _abi_pkg_version(sys_name)
            pkg = f"{sys_name}=={abi_ver}" if abi_ver else sys_name
            if sys_name == "numpy" and abi_ver:
                constraints.append(pkg)
                continue
        if name not in _PROTECTED_ABI_PKGS:
            install_specs.append(pkg)

    # Diffusers pipelines can import Transformers even though Diffusers lists it
    # as optional. Resolve both with the same Hub and tokenizers dependencies.
    if "diffusers" in explicit_names and "transformers" not in explicit_names:
        install_specs.append("transformers")

    if payload.get("gguf_profile") == "diffusers":
        gguf_dependencies.image_requirements(install_specs, explicit_names, constraints)

    conf: Dict[str, Any] = {
        "index_url": payload.get("index_url") or (getattr(family_venv, "index_url", None) if family_venv else None),
        "extra_index_url": payload.get("extra_index_urls")
        or (getattr(family_venv, "extra_index_url", None) if family_venv else None)
        or get_engine_virtualenv_extra_index_urls(model_engine),
        "find_links": payload.get("find_links")
        or (getattr(family_venv, "find_links", None) if family_venv else None),
        "index_strategy": (getattr(family_venv, "index_strategy", None) if family_venv else None)
        or get_engine_virtualenv_index_strategy(model_engine)
        or "first-index",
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
    if getattr(family_venv, "no_build_isolation", False):
        source_options.append(_NO_BUILD_ISOLATION)
    return list(dict.fromkeys(install_specs)), excludes, list(dict.fromkeys(constraints)), source_options


def _run_uv(command: List[str], operation: str, *, env: Optional[Dict[str, str]] = None) -> None:
    report(operation, "started")
    try:
        # Rust owns both pipes and drains them as uv runs. Keep its output out of
        # Python exceptions, and never accumulate a complete uv transcript in memory.
        result = subprocess.run(command, env=env)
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

    report("dependency_plan", "started")
    install_specs, excludes, constraints, source_options = _resolve_packages_from_v420(payload)
    report("dependency_plan", "succeeded")
    gpu_index = None
    if payload.get("llama_cuda_devices"):
        report("cuda_select", "started")
        gpu_index = llama_cuda.exclusive_index(payload, _detect_cuda_version())
        report("cuda_select", "succeeded")
    gpu_specs = []
    if gpu_index:
        from packaging.requirements import InvalidRequirement, Requirement
        from packaging.utils import canonicalize_name

        for spec in install_specs.copy():
            try:
                requirement = Requirement(spec)
            except InvalidRequirement:
                continue
            if canonicalize_name(requirement.name) == "xllamacpp":
                gpu_specs.append(spec)
                install_specs.remove(spec)
    os.makedirs(os.path.dirname(target_dir), exist_ok=True)

    created = False
    try:
        create = [uv_bin, "venv", "--python", base_python, target_dir]
        _run_uv(create, "uv_venv")
        created = True
        venv_python = os.path.join(target_dir, "Scripts", "python.exe") if os.name == "nt" else os.path.join(target_dir, "bin", "python")
        key = None
        if install_specs:
            install_env = None
            if _NO_BUILD_ISOLATION in source_options:
                index_options = [option for option in source_options if option != _NO_BUILD_ISOLATION]
                bootstrap = [pkg for pkg in _BUILD_BOOTSTRAP_PACKAGES if not _abi_pkg_version(pkg)]
                if bootstrap:
                    _run_uv(
                        [uv_bin, "pip", "install", "--python", venv_python, *index_options, *bootstrap],
                        "uv_build_dependencies",
                    )
                # Source builds may import torch while preparing metadata. Make
                # the same trusted ABI base visible without installing a second torch.
                install_env = dict(os.environ)
                paths = [install_env.get(key, "") for key in ("PYTHONPATH", "XF_ABI_SITE_PACKAGES")]
                install_env["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
                install_env["PYTHONDONTWRITEBYTECODE"] = "1"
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
                # A version-only CPU lock cannot prove CUDA support. Avoid
                # enumerating the entire ABI base for a key we cannot reuse.
                if not payload.get("llama_cuda_devices"):
                    key = dependency_plan.fingerprint(
                        payload, install_specs, excludes, constraints, source_options
                    )
                pins = dependency_plan.find_plan(payload.get("plan_root"), target_dir, key)
                if not dependency_plan.replay(target_dir, cmd, key, pins, _run_uv):
                    if pins:
                        # Never mix a partial offline install with a fresh solve.
                        shutil.rmtree(target_dir)
                        _run_uv(create, "uv_venv")
                    _run_uv([*cmd, *install_specs], "uv_install", env=install_env)
                    if payload.get("gguf_profile") == "vllm":
                        from .vllm_gguf import missing_specs
                        # Prefer the actual resolved wheel to the parent ABI.
                        child = os.path.join(target_dir, "Lib", "site-packages")
                        missing = missing_specs([child, *sys.path])
                        if missing:
                            _run_uv([*cmd, *install_specs, *missing], "uv_install", env=install_env)
                            install_specs.extend(pkg for pkg in missing if pkg not in install_specs)
                    dependency_plan.save_plan(target_dir, key, False)

        if gpu_specs:
            # Preserve the legacy 4.2 constraint even in the isolated solve.
            pins = [c for c in constraints if c.startswith("xllamacpp==")]
            llama_cuda.install_gpu_wheel(
                uv_bin, venv_python, gpu_index, [*gpu_specs, *pins], _run_uv,
                fresh=not install_specs, wheel_dir=payload.get("llama_wheel_dir"),
            )

        if payload.get("gguf_profile") == "llama":
            if gguf_dependencies.supplement_llama(
                uv_bin, venv_python, excludes, constraints, source_options, _run_uv,
                final_probe_by_supervisor=payload.get("final_probe_by_supervisor") is True,
            ):
                install_specs.append("gguf")
                dependency_plan.save_plan(target_dir, key, False)

        lib = "Lib" if os.name == "nt" else f"lib/python{sys.version_info.major}.{sys.version_info.minor}"
        sp = os.path.join(target_dir, lib, "site-packages")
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
            "installed_specs": [*install_specs, *gpu_specs],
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
    engine_mode = parser.add_mutually_exclusive_group()
    engine_mode.add_argument("--resolve-model-engine", action="store_true")
    engine_mode.add_argument("--resolve-image-engine", action="store_true")
    args = parser.parse_args()

    resolve_engine = args.resolve_model_engine or args.resolve_image_engine
    stage = "image_engine" if resolve_engine else "venv_provision"
    report(stage, "started")
    try:
        initialize_venv_and_abi()
        _install_lazy_model_pkg_shim()
        payload = json.loads(args.payload_json)
        if resolve_engine:
            if args.resolve_image_engine:
                payload["model_type"] = "image"
            with redirect_stdout(sys.stderr):
                _ensure_builtin_registered(payload["model_type"], model_name=payload["model_name"])
                res = {"model_engine": resolve_multimodal_engine(payload)}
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
