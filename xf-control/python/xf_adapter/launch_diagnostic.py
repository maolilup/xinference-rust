"""Convert upstream model-load exceptions into credential-free public error codes."""

from typing import Optional


def hub_launch_error(exc: Exception) -> Optional[str]:
    last = exc
    for _ in range(8):
        name = type(last).__name__
        response = getattr(last, "response", None)
        status = getattr(response, "status_code", getattr(last, "status_code", None))
        if name == "GatedRepoError" or status in (401, 403):
            return "hub_access_denied"
        if name in ("RepositoryNotFoundError", "RevisionNotFoundError", "NotExistError") or status == 404:
            return "hub_repository_unavailable"
        if isinstance(last, TimeoutError) or name in ("ConnectTimeout", "ReadTimeout", "ConnectError", "ConnectionError"):
            return "hub_connection_failed"
        if last.__cause__ is None or last.__cause__ is last:
            break
        last = last.__cause__
    if isinstance(exc, RuntimeError) and str(exc).startswith("Failed to download model '"):
        return "hub_download_failed"
    return None
