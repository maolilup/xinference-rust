"""Relay upstream weight-download progress from an isolated model process."""

import contextlib
import threading
from typing import Any, Callable, Iterator

from .cancel_hooks import RequestCancelledError

_INTERVAL_SECONDS = 1.0
_MAX_REPORTED_FILES = 256


@contextlib.contextmanager
def report_model_downloads(
    cancelled: threading.Event, emit: Callable[[dict[str, Any]], None]
) -> Iterator[None]:
    from xinference.model.utils import CancellableDownloader

    stopped = threading.Event()
    with CancellableDownloader(
        cancel_error_cls=RequestCancelledError, cancelled_event=cancelled
    ) as downloader:
        def report() -> None:
            had_files = False
            while not stopped.wait(_INTERVAL_SECONDS):
                files = downloader.get_download_progress_details()
                if not files and not had_files:
                    continue
                if len(files) > _MAX_REPORTED_FILES:
                    # Keep active bars visible in the bounded IPC view even when
                    # earlier entries are completed and retained by upstream.
                    files.sort(key=lambda file: file.get("status") == "completed")
                try:
                    emit({
                        "stage": "downloading" if files else "loading",
                        "progress": min(downloader.get_progress(), 0.99),
                        "download_files": files[:_MAX_REPORTED_FILES],
                    })
                except OSError:
                    return
                had_files = bool(files)

        reporter = threading.Thread(target=report, daemon=True, name="xf-model-download-progress")
        reporter.start()
        try:
            yield
        finally:
            stopped.set()
            reporter.join()
