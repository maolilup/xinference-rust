"""Server-owned ephemeral download worker (`python -S -B -u -m xf_adapter.download_worker`).

Spawned exclusively by Rust `DownloadManager` inside a Win32 Job Object so pause/cancel/shutdown
or crash leaves zero orphan processes. Never executes client-supplied commands or arbitrary paths.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

from .bootstrap_env import initialize_venv_and_abi
from .launch_download_progress import report_model_downloads
from .launch_diagnostic import hub_launch_error
from .worker_diagnostics import classify_failure, report, report_hub_failure

_MAX_ACTIVE_PROGRESS = 0.99


def _update_db(
    db_path: str,
    cache_uid: str,
    *,
    status: str | None = None,
    progress: float | None = None,
    download_files: List[Dict[str, Any]] | None = None,
    model_version: str | None = None,
) -> None:
    if not db_path:
        return
    conn = sqlite3.connect(db_path, timeout=10.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        sets = ["updated_at = ?"]
        vals: List[Any] = [time.time()]
        if status is not None:
            sets.append("status = ?")
            vals.append(status)
        if progress is not None:
            sets.append("progress = ?")
            vals.append(float(progress))
        if download_files is not None:
            sets.append("download_files = ?")
            vals.append(json.dumps(download_files, ensure_ascii=False))
        if model_version is not None:
            sets.append("model_version = ?")
            vals.append(model_version)
        vals.append(cache_uid)
        conn.execute(
            f"UPDATE download_tasks SET {', '.join(sets)} WHERE cache_uid = ? "
            "AND status IN ('pending', 'resuming', 'downloading')",
            vals,
        )
        conn.commit()
    finally:
        conn.close()


def _run_local_mirror_transfer(
    task: Dict[str, Any],
    mirror_dir: Path,
    cache_root: Path,
    db_path: str,
) -> Dict[str, Any]:
    """Resumable chunked transfer from a strictly server-configured local mirror directory."""
    cache_uid = str(task["cache_uid"])
    model_version = str(task.get("model_version") or task["model_name"].replace(".", "_"))
    model_name = str(task["model_name"])
    chunk_bytes = max(1024, int(os.environ.get("XF_DOWNLOAD_CHUNK_BYTES", "65536")))
    chunk_delay_ms = max(0, int(os.environ.get("XF_DOWNLOAD_CHUNK_DELAY_MS", "20")))

    # Resolve model directory inside server-trusted mirror root (no path traversal)
    candidates = [
        mirror_dir / model_version,
        mirror_dir / model_name.replace(".", "_"),
        mirror_dir / model_name,
    ]
    src_root = next((p for p in candidates if p.is_dir()), None)
    if src_root is None:
        raise FileNotFoundError(
            f"Model `{model_name}` (version `{model_version}`) not found in server local mirror"
        )

    files = sorted(p for p in src_root.rglob("*") if p.is_file())
    if not files:
        raise FileNotFoundError(f"Mirror directory for `{model_name}` contains no files")

    target_dir = cache_root / model_version
    target_dir.mkdir(parents=True, exist_ok=True)

    total_bytes = sum(p.stat().st_size for p in files)
    completed_bytes = 0
    file_entries: List[Dict[str, Any]] = []
    for f in files:
        rel = f.relative_to(src_root).as_posix()
        size = f.stat().st_size
        dst = target_dir / rel
        part = target_dir / f"{rel}.part"
        done_sz = 0
        if dst.is_file() and dst.stat().st_size == size:
            done_sz = size
        elif part.is_file():
            done_sz = min(part.stat().st_size, size)
        completed_bytes += done_sz
        file_entries.append(
            {
                "path": rel,
                "downloaded_bytes": done_sz,
                "total_bytes": size,
                "status": "completed" if done_sz == size else "downloading",
            }
        )

    for idx, src_file in enumerate(files):
        rel = src_file.relative_to(src_root).as_posix()
        file_size = src_file.stat().st_size
        dst = target_dir / rel
        part = target_dir / f"{rel}.part"
        dst.parent.mkdir(parents=True, exist_ok=True)

        if dst.is_file() and dst.stat().st_size == file_size:
            continue

        offset = part.stat().st_size if part.is_file() else 0
        if offset > file_size:
            offset = 0
            part.unlink(missing_ok=True)

        with open(src_file, "rb") as fin, open(part, "ab" if offset > 0 else "wb") as fout:
            fin.seek(offset)
            written = offset
            while written < file_size:
                buf = fin.read(chunk_bytes)
                if not buf:
                    break
                fout.write(buf)
                fout.flush()
                written += len(buf)
                completed_bytes += len(buf)
                file_entries[idx]["downloaded_bytes"] = written
                file_entries[idx]["status"] = (
                    "completed" if written >= file_size else "downloading"
                )
                frac = (completed_bytes / total_bytes) if total_bytes > 0 else 1.0
                _update_db(
                    db_path,
                    cache_uid,
                    progress=min(_MAX_ACTIVE_PROGRESS, frac),
                    download_files=file_entries,
                )
                if chunk_delay_ms > 0:
                    time.sleep(chunk_delay_ms / 1000.0)

        if written != file_size:
            raise OSError(f"Mirror file `{rel}` changed during download")
        os.replace(part, dst)

    info = {
        "model_version": model_version,
        "model_file_location": str(target_dir),
        "cache_status": True,
    }
    if task.get("model_type") == "LLM":
        model_format = task.get("model_format")
        size = task.get("model_size_in_billions")
        quantization = task.get("quantization")
        cache_name = f"{model_name.replace('.', '_')}-{model_format}-{size}b-{quantization}"
        if model_version == cache_name:
            info["model_version"] = f"{model_name}--{size}B--{model_format}--{quantization}"
        info.update(
            quantization=quantization,
            multimodal_projector=None,
            model_format=model_format,
            model_size_in_billions=size,
        )
    return info


def resolve_v420_cache_manager(task: Dict[str, Any]):
    """Resolve the exact upstream `v4.2.0` modality CacheManager without downloading yet."""
    from .model_engine import _ensure_builtin_registered, _install_lazy_model_pkg_shim

    _install_lazy_model_pkg_shim()
    from xinference.model.utils import resolve_download_hub  # type: ignore

    model_type = str(task.get("model_type") or "LLM")
    model_name = str(task["model_name"])
    model_engine = task.get("model_engine")
    model_format = task.get("model_format")
    model_size = task.get("model_size_in_billions")
    quantization = task.get("quantization")
    download_hub = resolve_download_hub(task.get("download_hub"), task.get("model_path"))

    if model_type == "LLM":
        from xinference.model.llm import (  # type: ignore
            BUILTIN_LLM_FAMILIES,
            load_model_family_from_json,
            register_custom_model,
        )
        from xinference.model.llm.cache_manager import LLMCacheManager  # type: ignore
        from xinference.model.llm.llm_family import match_llm  # type: ignore
        from .model_engine import _wrap_cache_method_two_tier

        _wrap_cache_method_two_tier(LLMCacheManager)
        if not BUILTIN_LLM_FAMILIES:
            load_model_family_from_json("models", BUILTIN_LLM_FAMILIES)
        register_custom_model()
        family = match_llm(
            model_name,
            model_format,
            model_size,
            quantization,
            download_hub=download_hub,
        )
        if family is None:
            raise ValueError(f"LLM model not found in v4.2.0 catalog: {model_name}")
        return LLMCacheManager(family), family

    _ensure_builtin_registered(model_type)
    if model_type == "audio":
        from xinference.model.audio.core import match_audio  # type: ignore
        from xinference.model.cache_manager import CacheManager  # type: ignore

        family = match_audio(
            model_name,
            download_hub=download_hub,
            model_engine=model_engine,
            quantization=quantization,
        )
        return CacheManager(family), family
    if model_type == "embedding":
        from xinference.model.embedding.cache_manager import EmbeddingCacheManager  # type: ignore
        from xinference.model.embedding.core import match_embedding  # type: ignore

        family = match_embedding(model_name, model_format, quantization, download_hub)
        return EmbeddingCacheManager(family), family
    if model_type == "rerank":
        from xinference.model.rerank.cache_manager import RerankCacheManager  # type: ignore
        from xinference.model.rerank.core import match_rerank  # type: ignore

        family = match_rerank(model_name, model_format, quantization, download_hub)
        return RerankCacheManager(family), family
    if model_type in {"image", "video", "world"}:
        from .multimodal_engine import resolve_visual_family

        family = resolve_visual_family(task, download_hub)
        if model_type == "image":
            from xinference.model.image.cache_manager import ImageCacheManager

            return ImageCacheManager(family), family
        if model_type == "video":
            from xinference.model.video.cache_manager import VideoCacheManager

            return VideoCacheManager(family), family
        from xinference.model.cache_manager import CacheManager

        return CacheManager(family), family
    raise ValueError(f"Unsupported download model_type: {model_type}")


def _run_v420_real_download(
    task: Dict[str, Any],
    cache_root: Path,
    db_path: str,
) -> Dict[str, Any] | List[Dict[str, Any]]:
    """Invoke real upstream `v4.2.0` modality CacheManager to download model weights."""
    cache_parent = cache_root.parent if cache_root.name == "v2" else cache_root
    os.environ["XINFERENCE_CACHE_DIR"] = str(cache_parent)

    cm, family = resolve_v420_cache_manager(task)
    cache_uid = str(task["cache_uid"])
    _update_db(db_path, cache_uid, model_version=Path(cm.get_cache_dir()).name)

    def report(snapshot: dict[str, Any]) -> None:
        if snapshot["stage"] != "downloading":
            return
        try:
            _update_db(
                db_path,
                cache_uid,
                progress=snapshot["progress"],
                download_files=snapshot["download_files"],
            )
        except sqlite3.OperationalError:
            # A busy store can skip a sample. The next snapshot covers the latest byte counts.
            pass

    with report_model_downloads(threading.Event(), report):
        if (task.get("model_type") == "image"
                and getattr(family, "model_format", None) == "ggufv2"
                and "ocr" in (family.model_ability or [])):
            model_path = cm.cache_ocr_gguf()
        else:
            model_path = cm.cache()
    info = family.to_version_info()
    # The cache may have been satisfied by the server's read-only cache tier.
    for entry in info if isinstance(info, list) else [info]:
        entry["model_file_location"] = model_path
        entry["cache_status"] = True
    return info


def _download() -> int:
    initialize_venv_and_abi()
    task_path = os.environ.get("XF_DOWNLOAD_TASK_JSON", "").strip()
    db_path = os.environ.get("XF_DOWNLOAD_DB_PATH", "").strip()
    cache_root_str = os.environ.get("XF_DOWNLOAD_CACHE_ROOT", "").strip()
    mirror_dir_str = os.environ.get("XF_DOWNLOAD_MIRROR_DIR", "").strip()
    is_resume = os.environ.get("XF_DOWNLOAD_IS_RESUME", "0") == "1"
    resuming_hold_ms = max(0, int(os.environ.get("XF_DOWNLOAD_RESUMING_HOLD_MS", "0")))

    if not task_path or not cache_root_str:
        report("download", "failed", "configuration")
        return 2

    with open(task_path, "r", encoding="utf-8") as f:
        task = json.load(f)

    cache_uid = str(task["cache_uid"])
    if is_resume and resuming_hold_ms > 0:
        time.sleep(resuming_hold_ms / 1000.0)

    _update_db(db_path, cache_uid, status="downloading")

    cache_root = Path(cache_root_str)
    result_path = Path(task_path).with_suffix(".result.json")
    try:
        if mirror_dir_str:
            version_info = _run_local_mirror_transfer(task, Path(mirror_dir_str), cache_root, db_path)
        else:
            version_info = _run_v420_real_download(task, cache_root, db_path)
        result_path.write_text(json.dumps({"version_info": version_info}), encoding="utf-8")
        return 0
    except Exception as exc:
        status = 400 if isinstance(exc, ValueError) else 503 if isinstance(exc, RuntimeError) else 500
        if mirror_dir_str and isinstance(exc, FileNotFoundError):
            code = "download_mirror_file_missing"
        else:
            code = hub_launch_error(exc) or (
                "download_invalid_parameters" if status == 400 else "download_failed"
            )
        result_path.write_text(json.dumps({"status": status, "code": code}), encoding="utf-8")
        report("download", "failed", code)
        if code.startswith("hub_"):
            report_hub_failure(exc)
        return 1


def main() -> int:
    report("download", "started")
    try:
        status = _download()
    except Exception as exc:
        report("download", "failed", classify_failure(exc))
        return 1
    if status == 0:
        report("download", "succeeded")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
