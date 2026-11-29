"""Report cumulative SDAPI engine progress over the original inference stream."""

from .cancel_hooks import RequestCancelledError


class SdapiProgressor:
    """Implement the stage interface used by the pinned image backends."""

    _MIN_PROGRESS_DELTA = 0.05

    def __init__(self, request_id, cancel_event, emit_json):
        self.request_id = request_id
        self._cancel_event = cancel_event
        self._emit_json = emit_json
        self._pending = [(0.0, 1.0)]
        self._current = (0.0, 1.0)
        self._parents = []
        self._reported = 0.0

    def _check_cancel(self):
        if self._cancel_event.is_set():
            raise RequestCancelledError("SDAPI generation cancelled")

    def split_stages(self, n_stage, stage_weight=None):
        self._check_cancel()
        if not self.request_id or n_stage == 0:
            return
        if stage_weight is None:
            start, end = self._current
            stage_weight = [
                start + (end - start) * index / n_stage
                for index in range(n_stage + 1)
            ]
        elif len(stage_weight) != n_stage + 1:
            raise ValueError(f"stage_weight should have size {n_stage + 1}")
        self._pending.extend(reversed(list(zip(stage_weight, stage_weight[1:]))))

    def activate_stage(self):
        self._check_cancel()
        if self.request_id:
            self._current = self._pending[-1]

    def __enter__(self):
        parent = self._current
        self.activate_stage()
        self._parents.append(parent)
        return self

    def __exit__(self, exc_type, _exc_value, _traceback):
        if self.request_id:
            self._pending.pop()
        parent = self._parents.pop()
        try:
            if exc_type is None:
                self.set_progress(1.0)
        finally:
            self._current = parent

    def set_progress(self, progress, info=None, details=None):
        self._check_cancel()
        if not self.request_id:
            return
        start, end = self._current
        scaled = start + (end - start) * float(progress)
        if scaled <= self._reported:
            return
        if self._reported == 0.0 or scaled - self._reported >= self._MIN_PROGRESS_DELTA or progress >= 1.0:
            self._emit_json({"progress": scaled})
            self._reported = scaled
