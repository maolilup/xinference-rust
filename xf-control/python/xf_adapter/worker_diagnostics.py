"""Fixed diagnostic fields consumed by the Rust child stderr collector."""

from __future__ import annotations

import sys


def report(
    stage: str, status: str, error_class: str = "none", exit_code: int | None = None,
) -> None:
    code = "-" if exit_code is None else str(exit_code & 0xFFFF_FFFF)
    try:
        sys.stderr.write(f"XF_DIAGNOSTIC_V1 {stage} {status} {error_class} {code}\n")
        sys.stderr.flush()
    except (OSError, ValueError):
        pass


def classify_failure(exc: Exception) -> str:
    if isinstance(exc, (ValueError, TypeError)):
        return "invalid_input"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, OSError):
        return "io"
    if isinstance(exc, ImportError):
        return "import"
    if type(exc).__name__ in ("OutOfMemoryError", "CUDAOutOfMemoryError"):
        return "cuda_out_of_memory"
    return "engine"
