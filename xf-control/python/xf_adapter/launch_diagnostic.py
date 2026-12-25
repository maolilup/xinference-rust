"""Convert upstream model-load exceptions into credential-free public error codes."""

import re
from importlib import import_module
from typing import Iterator, Optional
from urllib.parse import parse_qs, unquote, urlsplit


class LlamaCppDependencyError(ImportError):
    """The selected Python environment cannot load xllamacpp."""


def check_gguf_engine_dependency(params: dict, mismatch: ValueError) -> None:
    """Explain a llama.cpp selection error after the upstream factory resolves the spec."""
    model_name = params["model_name"]
    model_type = params["model_type"]
    model_format = params.get("model_format")
    if model_type not in ("LLM", "embedding", "rerank") or model_format not in (None, "ggufv2"):
        return

    prefix = f"Model {model_name} cannot be run on engine "
    message = str(mismatch)
    if not message.startswith(prefix):
        return
    engine = message[len(prefix):].split(",", 1)[0].removesuffix(".")
    if engine.casefold().replace("_", ".") != "llama.cpp":
        return

    from xinference.model.utils import resolve_download_hub

    model_path = params.get("model_path")
    hub = resolve_download_hub(params.get("download_hub"), model_path)
    quantization = params.get("quantization")
    try:
        if model_type == "LLM":
            from xinference.model.llm.llm_family import match_llm

            family = match_llm(
                model_name, model_format, params.get("model_size_in_billions"), quantization, hub, model_path
            )
        elif model_type == "embedding":
            from xinference.model.embedding.embed_family import match_embedding

            family = match_embedding(model_name, model_format, quantization, hub)
        else:
            from xinference.model.rerank.rerank_family import match_rerank

            family = match_rerank(model_name, model_format, quantization, hub)
    except ValueError:
        return

    if family is None or not family.model_specs or family.model_specs[0].model_format != "ggufv2":
        return
    try:
        import_module("xllamacpp")
    except Exception as exc:
        raise LlamaCppDependencyError("xllamacpp could not be loaded") from exc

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
    if isinstance(exc, LlamaCppDependencyError):
        return "launch_llamacpp_dependency"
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
