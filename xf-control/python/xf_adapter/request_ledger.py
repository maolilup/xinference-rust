"""3-segment monotonic `request_seq` ledger enforcing atomic dedup and zero-leak cancellation.

Frozen v7 invariants:
1. `closed_watermark`: every seq <= closed_watermark is permanently closed and rejected.
2. `in_flight`: requests atomically admitted BEFORE queueing or engine entry; duplicate INVOKE
   while in-flight is rejected so the engine executes each seq at most once per generation.
3. `settled`: bounded set of completed or early-cancelled seqs above `closed_watermark`.
   NEVER evicts records to admit late or duplicate requests: if `settled` hits `max_settled`
   or an early-cancel entry exceeds `cancel_wait_s` without advancing `closed_watermark`,
   the ledger immediately invalidates the entire generation so the data channel resets.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


class RequestRejectedError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class GenerationInvalidatedError(Exception):
    def __init__(self, reason: str, snapshot: Dict[str, int]):
        super().__init__(reason)
        self.reason = reason
        self.snapshot = snapshot


@dataclass
class InFlightEntry:
    request_seq: int
    cancel_event: threading.Event
    admitted_at: float


@dataclass
class SettledEntry:
    reason: str
    recorded_at: float
    early_cancel: bool


class RequestLedger:
    def __init__(
        self,
        max_settled: int = 4096,
        cancel_wait_ms: int = 30000,
        max_in_flight: int = 1,
    ):
        if max_settled <= 0:
            raise ValueError("max_settled must be > 0")
        if cancel_wait_ms <= 0:
            raise ValueError("cancel_wait_ms must be > 0")
        if max_in_flight <= 0:
            raise ValueError("max_in_flight must be > 0")
        self._lock = threading.Lock()
        self._max_settled = max_settled
        self._cancel_wait_s = cancel_wait_ms / 1000.0
        self._max_in_flight = max_in_flight
        self._closed_watermark = 0
        self._in_flight: Dict[int, InFlightEntry] = {}
        self._settled: Dict[int, SettledEntry] = {}
        self._invalidated_reason: Optional[str] = None

    def _snapshot_unlocked(self) -> Dict[str, int]:
        return {
            "closed_watermark": self._closed_watermark,
            "settled_count": len(self._settled),
            "in_flight_count": len(self._in_flight),
        }

    def _compact_watermark_unlocked(self) -> None:
        while (self._closed_watermark + 1) in self._settled and (
            self._closed_watermark + 1
        ) not in self._in_flight:
            self._closed_watermark += 1
            del self._settled[self._closed_watermark]

    def _check_health_unlocked(self, now: float) -> Optional[str]:
        if self._invalidated_reason is not None:
            return self._invalidated_reason
        for seq, entry in self._settled.items():
            if entry.early_cancel and (now - entry.recorded_at) >= self._cancel_wait_s:
                self._invalidated_reason = (
                    f"early_cancel_wait_window_expired(seq={seq})"
                )
                return self._invalidated_reason
        if len(self._settled) >= self._max_settled:
            self._invalidated_reason = (
                f"settled_capacity_exhausted(limit={self._max_settled})"
            )
            return self._invalidated_reason
        return None

    def check_health(self, now: Optional[float] = None) -> Optional[Tuple[str, Dict[str, int]]]:
        ts = time.monotonic() if now is None else now
        with self._lock:
            reason = self._check_health_unlocked(ts)
            if reason is not None:
                return reason, self._snapshot_unlocked()
            return None

    def admit_invoke(
        self, request_seq: int, now: Optional[float] = None
    ) -> InFlightEntry:
        ts = time.monotonic() if now is None else now
        with self._lock:
            reason = self._check_health_unlocked(ts)
            if reason is not None:
                raise GenerationInvalidatedError(reason, self._snapshot_unlocked())

            if request_seq <= 0:
                raise RequestRejectedError(
                    "invalid_request_seq", "request_seq must be >= 1"
                )
            if request_seq <= self._closed_watermark:
                raise RequestRejectedError(
                    "duplicate_or_late_request",
                    f"request_seq {request_seq} <= closed_watermark {self._closed_watermark}",
                )
            if request_seq in self._in_flight:
                raise RequestRejectedError(
                    "duplicate_in_flight_request",
                    f"request_seq {request_seq} is already in-flight",
                )
            if request_seq in self._settled:
                settled = self._settled[request_seq]
                if settled.early_cancel:
                    code = "already_cancelled"
                elif settled.reason == "rejected_busy":
                    code = "duplicate_rejected_request"
                else:
                    code = "duplicate_completed_request"
                raise RequestRejectedError(
                    code,
                    f"request_seq {request_seq} already settled ({settled.reason})",
                )
            # Enforce per-replica in-flight concurrency bound (M2: strictly 1 in-flight per replica).
            # Each request_seq in a generation is single-use: a busy-rejected seq is terminally
            # settled (`rejected_busy`) so it never leaves a permanent sequence gap that freezes
            # `closed_watermark`, and any later duplicate of that seq is rejected without execution.
            if len(self._in_flight) >= self._max_in_flight:
                self._settled[request_seq] = SettledEntry(
                    reason="rejected_busy",
                    recorded_at=ts,
                    early_cancel=False,
                )
                self._compact_watermark_unlocked()
                if len(self._settled) >= self._max_settled:
                    self._invalidated_reason = (
                        f"settled_capacity_exhausted(limit={self._max_settled})"
                    )
                    raise GenerationInvalidatedError(
                        self._invalidated_reason,
                        self._snapshot_unlocked(),
                    )
                raise RequestRejectedError(
                    "replica_busy",
                    f"replica already has {len(self._in_flight)} in-flight request(s); max_in_flight={self._max_in_flight}",
                )

            entry = InFlightEntry(
                request_seq=request_seq,
                cancel_event=threading.Event(),
                admitted_at=ts,
            )
            self._in_flight[request_seq] = entry
            return entry

    def record_cancel(
        self, request_seq: int, now: Optional[float] = None
    ) -> Tuple[str, bool, Dict[str, int]]:
        """Record a CANCEL signal from the independent control channel.

        Returns `(status, generation_invalidated, snapshot)`.
        """
        ts = time.monotonic() if now is None else now
        with self._lock:
            reason = self._check_health_unlocked(ts)
            if reason is not None:
                return f"generation_invalidated:{reason}", True, self._snapshot_unlocked()

            if request_seq <= 0:
                return "invalid_seq", False, self._snapshot_unlocked()

            if request_seq in self._in_flight:
                self._in_flight[request_seq].cancel_event.set()
                return "cancelled_in_flight", False, self._snapshot_unlocked()

            if request_seq <= self._closed_watermark or request_seq in self._settled:
                return "already_settled", False, self._snapshot_unlocked()

            # Early CANCEL arriving before INVOKE: never evict; invalidate if full.
            if len(self._settled) >= self._max_settled:
                self._invalidated_reason = (
                    f"settled_capacity_exhausted(limit={self._max_settled})"
                )
                return (
                    f"generation_invalidated:{self._invalidated_reason}",
                    True,
                    self._snapshot_unlocked(),
                )

            self._settled[request_seq] = SettledEntry(
                reason="early_cancel",
                recorded_at=ts,
                early_cancel=True,
            )
            self._compact_watermark_unlocked()
            # Re-check capacity after insertion (if watermark did not advance).
            if len(self._settled) >= self._max_settled:
                self._invalidated_reason = (
                    f"settled_capacity_exhausted(limit={self._max_settled})"
                )
                return (
                    f"generation_invalidated:{self._invalidated_reason}",
                    True,
                    self._snapshot_unlocked(),
                )
            return "recorded_early_cancel", False, self._snapshot_unlocked()

    def mark_completed(
        self, request_seq: int, *, cancelled: bool = False, now: Optional[float] = None
    ) -> Optional[Tuple[str, Dict[str, int]]]:
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._in_flight.pop(request_seq, None)
            if request_seq > self._closed_watermark and request_seq not in self._settled:
                self._settled[request_seq] = SettledEntry(
                    reason="cancelled" if cancelled else "completed",
                    recorded_at=ts,
                    early_cancel=False,
                )
            self._compact_watermark_unlocked()
            reason = self._check_health_unlocked(ts)
            if reason is not None:
                return reason, self._snapshot_unlocked()
            return None

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            snap: Dict[str, object] = dict(self._snapshot_unlocked())
            snap["invalidated_reason"] = self._invalidated_reason
            return snap
