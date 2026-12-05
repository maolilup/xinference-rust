"""Convert upstream model-load exceptions into credential-free public error codes."""

from typing import Optional


def hub_launch_error(exc: Exception) -> Optional[str]:
    last = exc
    reason = None
    for _ in range(8):
        name = type(last).__name__
        response = getattr(last, "response", None)
        status = getattr(response, "status_code", getattr(last, "status_code", None))
        if name == "GatedRepoError" or status in (401, 403):
            return "hub_access_denied"
        if name in ("RepositoryNotFoundError", "RevisionNotFoundError", "NotExistError") or status == 404:
            reason = "hub_repository_unavailable"
        elif reason is None and (
            isinstance(last, TimeoutError)
            or name in ("ConnectTimeout", "ReadTimeout", "ConnectError", "ConnectionError")
        ):
            reason = "hub_connection_failed"
        cause = last.__cause__
        if cause is None and not last.__suppress_context__:
            cause = last.__context__
        if cause is None or cause is last:
            break
        last = cause
    if reason is not None:
        return reason
    if isinstance(exc, RuntimeError) and str(exc).startswith("Failed to download model '"):
        return "hub_download_failed"
    return None


def model_launch_error(exc: Exception) -> str:
    reason = hub_launch_error(exc)
    if reason is not None:
        return reason
    if isinstance(exc, ValueError):
        message = str(exc)
        if " cannot be run on engine " in message or (
            message.startswith("Engine ") and " is not listed in virtualenv packages " in message
        ):
            return "launch_engine_mismatch"
        return "launch_invalid_parameters"
    if isinstance(exc, TypeError):
        return "launch_engine_arguments"
    if isinstance(exc, ImportError):
        return "launch_missing_dependency"
    if isinstance(exc, OSError):
        return "launch_io_error"
    if type(exc).__name__ in ("OutOfMemoryError", "CUDAOutOfMemoryError"):
        return "launch_out_of_memory"
    if isinstance(exc, RuntimeError):
        return "launch_runtime_error"
    return "launch_failed"
