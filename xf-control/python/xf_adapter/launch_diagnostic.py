"""Convert upstream model-load exceptions into credential-free public error codes."""

import re
from typing import Iterator, Optional
from urllib.parse import parse_qs, unquote, urlsplit

_REPO_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,47}\Z")
_REVISION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./-]{0,79}\Z")


def _exception_chain(exc: Exception) -> Iterator[BaseException]:
    last: BaseException = exc
    for _ in range(8):
        yield last
        cause = last.__cause__
        if cause is None and not last.__suppress_context__:
            cause = last.__context__
        if cause is None or cause is last:
            return
        last = cause


def hub_failure_context(exc: Exception) -> tuple[str, str, str, int] | None:
    """Return only validated identifiers and status from a known Hub response."""
    for error in _exception_chain(exc):
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
        if not isinstance(status, int) or not 400 <= status <= 599:
            continue
        request = getattr(response, "request", None)
        raw_url = getattr(request, "url", None) or getattr(response, "url", None)
        if raw_url is None:
            continue
        try:
            url = urlsplit(str(raw_url))
        except ValueError:
            continue
        parts = url.path.strip("/").split("/")
        revision = "-"
        if url.hostname == "huggingface.co":
            provider = "huggingface"
            if parts[:2] == ["api", "models"]:
                parts = parts[2:]
            if len(parts) >= 4 and parts[2] in ("revision", "resolve", "raw", "tree"):
                revision = unquote(parts[3])
        elif url.hostname in ("modelscope.cn", "www.modelscope.cn") and parts[:3] == ["api", "v1", "models"]:
            provider = "modelscope"
            parts = parts[3:]
            revision = parse_qs(url.query).get("Revision", ["-"])[0]
        else:
            continue
        if len(parts) >= 2 and all(_REPO_PART.fullmatch(part) for part in parts[:2]):
            return provider, "/".join(parts[:2]), revision if _REVISION.fullmatch(revision) else "-", status
    return None


def hub_launch_error(exc: Exception) -> Optional[str]:
    reason = None
    for last in _exception_chain(exc):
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
