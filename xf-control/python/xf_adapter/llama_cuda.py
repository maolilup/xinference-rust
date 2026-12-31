"""Select and verify xllamacpp builds independently of the PyPI version."""

from __future__ import annotations

import os
from typing import Any

# uv combines inherited sources with CLI flags. CPU and CUDA wheels share
# distribution names AND versions, so index priority alone cannot disambiguate.
_SOURCE_KEYS = {
    "INDEX", "DEFAULT_INDEX", "INDEX_URL", "EXTRA_INDEX_URL", "NO_INDEX",
    "FIND_LINKS", "CONFIG_FILE", "INDEX_STRATEGY", "TORCH_BACKEND", "OVERRIDE", "CONSTRAINT",
}


def cuda_available() -> bool:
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


def install_gpu_wheel(uv, python, index, specs, run, *, fresh=False):
    env = {k: v for k, v in os.environ.items()
           if k.removeprefix("UV_").removeprefix("PIP_") not in _SOURCE_KEYS}
    # --reinstall-package implies --refresh-package. A pristine venv cannot
    # contain a CPU wheel. Keep the forced replacement after a mixed install.
    replace = [] if fresh else ["--reinstall-package", "xllamacpp"]
    run([uv, "pip", "install", "--no-config", "--python", python,
         "--index-url", index, "--only-binary", ":all:", "--no-deps",
         *replace, *specs], "uv_cuda_install", env=env)
