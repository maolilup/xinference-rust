"""CPython `-S` virtualenv prefix restoration, stale `.pth` filtering, and ABI base injection.

Runs strictly using Python stdlib BEFORE any third-party package is imported.
Guarantees:
1. Restores `sys.prefix` and `sys.exec_prefix` to the target venv root (matching `site.venv()`),
   while keeping `sys.base_prefix` / `sys.base_exec_prefix` pointed at the base interpreter.
2. Mounts `<venv_root>/Lib/site-packages` and processes legitimate `.pth` files while explicitly
   skipping `_xinference_parent.pth` (zero disk writes to read-only production venvs).
3. Injects ABI-matched (`3.12` / `3.11`) read-only v4.2.0 base site-packages from `XF_ABI_SITE_PACKAGES`.
4. Honors `include-system-site-packages = true` in `pyvenv.cfg` at lowest priority.
"""

from __future__ import annotations

import os
import site
import sys
from typing import Dict, List, Optional, Set, Tuple

from .module_probe import find_module_spec, package_provenance

SKIPPED_PTH_NAMES = frozenset({"_xinference_parent.pth"})


def _norm_case(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _find_venv_root() -> Tuple[Optional[str], Dict[str, str]]:
    exe_dir = os.path.dirname(os.path.abspath(sys.executable))
    candidates = [exe_dir, os.path.dirname(exe_dir)]
    for cand in candidates:
        cfg_path = os.path.join(cand, "pyvenv.cfg")
        if os.path.isfile(cfg_path):
            parsed: Dict[str, str] = {}
            try:
                with open(cfg_path, "r", encoding="utf-8", errors="replace") as f:
                    for raw in f:
                        line = raw.strip()
                        if not line or line.startswith("#") or "=" not in line:
                            continue
                        k, v = line.split("=", 1)
                        parsed[k.strip().lower()] = v.strip()
            except OSError:
                pass
            return os.path.abspath(cand), parsed
    return None, {}


def _add_path_once(path: str, known: Set[str]) -> None:
    if not path or not os.path.isdir(path):
        return
    norm = _norm_case(path)
    if norm not in known:
        sys.path.append(os.path.abspath(path))
        known.add(norm)


def _process_pth_file(
    sitedir: str, pth_name: str, known: Set[str], skipped_pth: List[str]
) -> None:
    full_path = os.path.join(sitedir, pth_name)
    if pth_name.lower() in SKIPPED_PTH_NAMES:
        skipped_pth.append(full_path)
        return
    try:
        with open(full_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("import ", "import\t")):
            try:
                exec(line, {"__file__": full_path})  # noqa: S102 - matches CPython site.addpackage
            except Exception:
                pass
            continue
        target = line if os.path.isabs(line) else os.path.join(sitedir, line)
        _add_path_once(target, known)


def _mount_sitedir_filtered(
    sitedir: str, known: Set[str], skipped_pth: List[str]
) -> None:
    if not sitedir or not os.path.isdir(sitedir):
        return
    abs_dir = os.path.abspath(sitedir)
    _add_path_once(abs_dir, known)
    try:
        names = sorted(os.listdir(abs_dir))
    except OSError:
        return
    for name in names:
        if name.lower().endswith(".pth"):
            _process_pth_file(abs_dir, name, known, skipped_pth)


def _resolve_hf_login_path() -> None:
    """Apply huggingface_hub expansion rules before importing any site packages."""
    base = os.environ.pop("XF_HF_TOKEN_BASE_DIR", None)
    path = os.environ.get("HF_TOKEN_PATH")
    if base and path:
        expanded = os.path.expandvars(os.path.expanduser(path))
        os.environ["HF_TOKEN_PATH"] = os.path.join(base, expanded)


def initialize_venv_and_abi() -> Dict[str, object]:
    """Restore venv prefixes and assemble isolated `sys.path` under `python -S`."""
    _resolve_hf_login_path()
    # Rust accepts boolean words, while v4.2.0 parses this setting with int().
    virtualenv_flag = os.environ.get("XINFERENCE_ENABLE_VIRTUAL_ENV")
    if virtualenv_flag is not None:
        disabled = virtualenv_flag.strip().lower() in {"0", "false", "no", "off"}
        os.environ["XINFERENCE_ENABLE_VIRTUAL_ENV"] = "0" if disabled else "1"
    venv_root, cfg = _find_venv_root()
    if venv_root:
        sys.prefix = venv_root
        sys.exec_prefix = venv_root
        os.environ["VIRTUAL_ENV"] = venv_root
        try:
            site.PREFIXES = [sys.prefix, sys.exec_prefix]
        except Exception:
            pass

    known: Set[str] = {_norm_case(p) for p in sys.path if p}
    skipped_pth: List[str] = []
    injected_abi_paths: List[str] = []

    # 1. Target venv's own Lib/site-packages (highest priority, filtering `_xinference_parent.pth`).
    if venv_root:
        venv_sp = os.path.join(venv_root, "Lib", "site-packages")
        _mount_sitedir_filtered(venv_sp, known, skipped_pth)

    # 2. ABI-matched read-only v4.2.0 base site-packages (from Rust xf-config via env).
    abi_env = os.environ.get("XF_ABI_SITE_PACKAGES", "").strip()
    if abi_env:
        for entry in abi_env.split(os.pathsep):
            entry = entry.strip()
            if entry and os.path.isdir(entry):
                _mount_sitedir_filtered(entry, known, skipped_pth)
                injected_abi_paths.append(os.path.abspath(entry))

    # 3. Base interpreter system site-packages ONLY if pyvenv.cfg enables it.
    include_sys = cfg.get("include-system-site-packages", "false").lower() == "true"
    if include_sys:
        base_sp = os.path.join(sys.base_prefix, "Lib", "site-packages")
        _mount_sitedir_filtered(base_sp, known, skipped_pth)

    # Re-apply `site.USER_SITE` disabled under `-S`; never pull arbitrary user-roaming site packages.
    return {
        "venv_root": venv_root,
        "skipped_pth_files": skipped_pth,
        "injected_abi_paths": injected_abi_paths,
        "include_system_site_packages": include_sys,
    }


def collect_env_probe(
    bootstrap_info: Dict[str, object], *, probe_xinference: bool = True, verify_imports: bool = False
) -> Dict[str, object]:
    """Collect module provenance & ABI metadata for the Rust `HELLO` self-check."""
    xinference_file: Optional[str] = None
    xinference_version: Optional[str] = None
    xoscar_file: Optional[str] = None
    xoscar_version: Optional[str] = None
    native_modules: Dict[str, str] = {}

    if probe_xinference:
        xinference_file, xinference_version = package_provenance(
            "xinference", verify_import=verify_imports
        )
        xoscar_file, xoscar_version = package_provenance("xoscar", verify_import=verify_imports)

    # Locate key native extension binaries without initializing CUDA or allocating VRAM.
    for mod_name in (
        "pydantic_core._pydantic_core",
        "xoscar.core",
        "numpy._core._multiarray_umath",
        "torch",
    ):
        try:
            spec = find_module_spec(mod_name)
            if spec and spec.origin:
                native_modules[mod_name] = spec.origin
        except Exception:
            pass

    ver = sys.version_info
    return {
        "pid": os.getpid(),
        "python_version": f"{ver.major}.{ver.minor}.{ver.micro}",
        "python_abi": f"{ver.major}.{ver.minor}",
        "python_executable": os.path.abspath(sys.executable),
        "dont_write_bytecode": bool(sys.dont_write_bytecode),
        "sys_prefix": os.path.abspath(sys.prefix),
        "sys_exec_prefix": os.path.abspath(sys.exec_prefix),
        "sys_base_prefix": os.path.abspath(sys.base_prefix),
        "sys_base_exec_prefix": os.path.abspath(sys.base_exec_prefix),
        "venv_root": bootstrap_info.get("venv_root"),
        "skipped_pth_files": list(bootstrap_info.get("skipped_pth_files", [])),
        "injected_abi_paths": list(bootstrap_info.get("injected_abi_paths", [])),
        "xinference_file": xinference_file,
        "xinference_version": xinference_version,
        "xoscar_file": xoscar_file,
        "xoscar_version": xoscar_version,
        "native_modules": native_modules,
    }
