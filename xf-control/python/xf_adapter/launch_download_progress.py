"""Relay upstream weight-download progress from an isolated model process."""

import contextlib
import threading
from weakref import WeakKeyDictionary
from typing import Any, Callable, Iterator

from .cancel_hooks import RequestCancelledError

_INTERVAL_SECONDS = 1.0
_MAX_REPORTED_FILES = 256


class _DownloadActivity:
    """Private heartbeat keyed by bar lifetime, independent of display names."""

    def __init__(self) -> None:
        self._high_water: WeakKeyDictionary[Any, int] = WeakKeyDictionary()
        self._sequence = 0

    def sample(self, source: Any) -> int | None:
        snapshots = getattr(source, "_progress_snapshots", None)
        if not callable(snapshots):
            return None
        _, bars = snapshots()
        advanced = False
        for bar in bars:
            if getattr(bar, "disable", False) or str(getattr(bar, "unit", "")).lower() not in {
                "b", "byte", "bytes"
            }:
                continue
            try:
                count = int(bar.n or 0)
                if count > self._high_water.get(bar, 0):
                    self._high_water[bar] = count
                    advanced = True
            except (AttributeError, TypeError, ValueError, OverflowError):
                # Nonstandard progress objects retain the legacy byte comparison.
                return None
        if advanced:
            self._sequence += 1
        return self._sequence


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
            activity = _DownloadActivity()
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
                    snapshot = {
                        "stage": "downloading" if files else "loading",
                        "progress": min(downloader.get_progress(), 0.99),
                        "download_files": files[:_MAX_REPORTED_FILES],
                    }
                    sequence = activity.sample(downloader)
                    if sequence is not None:
                        snapshot["download_activity"] = sequence
                    emit(snapshot)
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
