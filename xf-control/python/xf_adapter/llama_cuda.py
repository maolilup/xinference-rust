"""Select and verify xllamacpp builds independently of the PyPI version."""

from __future__ import annotations

import os
import re
import zipfile
from pathlib import Path
from typing import Any

# uv combines inherited sources with CLI flags. CPU and CUDA wheels share
# distribution names AND versions, so index priority alone cannot disambiguate.
_SOURCE_KEYS = {
    "INDEX", "DEFAULT_INDEX", "INDEX_URL", "EXTRA_INDEX_URL", "NO_INDEX",
    "FIND_LINKS", "CONFIG_FILE", "INDEX_STRATEGY", "TORCH_BACKEND", "OVERRIDE", "CONSTRAINT",
}


def _visible_driver_device() -> bool:
    """Probe in the masked provisioner process, never in the model worker."""
    import ctypes

    # System32 only, never a DLL from the current directory.
    driver = ctypes.WinDLL("nvcuda.dll", winmode=0x00000800)
    count = ctypes.c_int()
    return (driver.cuInit(0) == 0
            and driver.cuDeviceGetCount(ctypes.byref(count)) == 0
            and count.value > 0)


def cuda_available() -> bool:
    # This only selects the candidate index. The installed xllamacpp still
    # has to enumerate CUDA under the same mask before Rust publishes it.
    if os.name == "nt":
        try:
            if _visible_driver_device():
                return True
        except (OSError, AttributeError):
            pass
    import torch

    return torch.cuda.is_available()


def has_cuda_backend() -> bool:
    """Probe the actual native library in the target interpreter, not torch."""
    try:
        import xllamacpp as backend

        gpu_type = backend.ggml_backend_dev_type.GGML_BACKEND_DEVICE_TYPE_GPU
        return any(
            d.get("type") == gpu_type and str(d.get("name", "")).upper().startswith("CUDA")
            for d in backend.get_device_info()
        )
    except Exception:
        return False


def exclusive_index(payload: dict[str, Any], cuda_version: str | None) -> str | None:
    if not payload.get("llama_cuda_devices"):
        return None
    if str(payload.get("index_url") or "").strip() or payload.get("extra_index_urls") or payload.get("find_links"):
        return None
    if any(os.getenv(k, "").strip().lower() in {"1", "true", "yes", "on"}
           for k in ("XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", "UV_OFFLINE", "UV_NO_INDEX", "PIP_NO_INDEX")):
        return None
    from xinference.core import virtual_env_manager

    # Older, explicitly supplied bases may lack the 4.3 index map.
    get_xllamacpp_cuda_index_url = getattr(virtual_env_manager, "get_xllamacpp_cuda_index_url", None)
    if get_xllamacpp_cuda_index_url is None:
        return None

    index = get_xllamacpp_cuda_index_url(cuda_version)
    if not index:
        return None
    # Respect the same physical mask as the subsequent native backend probe.
    old = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = payload["llama_cuda_devices"]
        return index if cuda_available() else None
    finally:
        if old is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old


def local_cuda_wheel(directory, index, specs) -> Path | None:
    """Look only in the server wheelhouse, never in other model environments.

    Windows CPU and CUDA releases share filenames. A matching ABI plus a
    bundled cuBLAS and delvewheel CUDA build marker distinguish the GPU wheel.
    The native device probe remains mandatory before publication.
    """
    if not directory:
        return None
    from packaging.requirements import Requirement
    from packaging.tags import sys_tags
    from packaging.utils import InvalidWheelFilename, parse_wheel_filename

    requirements = [Requirement(spec) for spec in specs]
    if not requirements or any(req.url for req in requirements):
        return None
    channel = index.rstrip("/").rsplit("/", 1)[-1]
    if not re.fullmatch(r"cu[0-9]{3}", channel):
        return None
    major, minor = channel[2:4], channel[4:]
    marker = re.compile(rf"CUDA[/\\]+v{major}\.{minor}[/\\]", re.I)
    supported = set(sys_tags())
    candidates = []
    root = Path(directory)
    if not root.is_dir():
        return None
    for wheel in root.glob("xllamacpp-*.whl"):
        try:
            name, version, _, tags = parse_wheel_filename(wheel.name)
            if name != "xllamacpp" or not tags.intersection(supported):
                continue
            if any(not req.specifier.contains(version) for req in requirements):
                continue
            if wheel.is_symlink() or not wheel.is_file():
                continue
            with zipfile.ZipFile(wheel) as archive:
                meta = archive.getinfo(f"xllamacpp-{version}.dist-info/DELVEWHEEL")
                if meta.file_size > 65536 or not marker.search(archive.read(meta).decode("utf-8")):
                    continue
                if not any(n.startswith(f"xllamacpp.libs/cublas64_{major}") and n.endswith(".dll")
                           for n in archive.namelist()):
                    continue
            candidates.append((version, wheel))
        except (InvalidWheelFilename, OSError, ValueError, KeyError, zipfile.BadZipFile):
            continue
    return max(candidates)[1] if candidates else None


def install_gpu_wheel(uv, python, index, specs, run, *, fresh=False, wheel_dir=None):
    env = {k: v for k, v in os.environ.items()
           if k.removeprefix("UV_").removeprefix("PIP_") not in _SOURCE_KEYS}
    # --reinstall-package implies --refresh-package. A pristine venv cannot
    # contain a CPU wheel. Keep the forced replacement after a mixed install.
    replace = [] if fresh else ["--reinstall-package", "xllamacpp"]
    cmd = [uv, "pip", "install", "--no-config", "--python", python,
           "--only-binary", ":all:", "--no-deps", *replace]
    wheel = local_cuda_wheel(wheel_dir, index, specs)
    if wheel is not None:
        run([*cmd, "--offline", "--no-index", str(wheel.resolve())], "uv_cuda_local", env=env)
    else:
        run([*cmd, "--index-url", index, *specs], "uv_cuda_install", env=env)
