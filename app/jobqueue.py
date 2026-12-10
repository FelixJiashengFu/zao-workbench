"""A FIFO job lock so the workbench's queue is visible instead of implicit.

Every heavy task (encode / train / predict / EGMOF) already serialised on a
single ``threading.Lock``, but a plain lock grants itself in whatever order the
OS wakes threads in, and nothing could report who was waiting. ``FifoJobLock``
keeps the same one-at-a-time guarantee, hands the lock out in submission order,
and can describe the queue at any moment for ``GET /api/queue``.

Standard library only, so it is importable and testable without numpy, torch or
RDKit.
"""

from __future__ import annotations

import threading
import time
from typing import Any


class _Ticket:
    __slots__ = ("job_id", "kind", "label", "seq", "submitted_at", "started_at", "dropped")

    def __init__(self, job_id: str, kind: str, label: str, seq: int) -> None:
        self.job_id = job_id
        self.kind = kind
        self.label = label
        self.seq = seq
        self.submitted_at = time.time()
        self.started_at: float | None = None
        self.dropped = False


class QueueFullError(RuntimeError):
    """Raised by ``FifoJobLock.submit`` when the queue has reached ``max_queue_size``."""


class FifoJobLock:
    """Mutual exclusion with first-come-first-served ordering and introspection."""

    def __init__(self, max_queue_size: int | None = 32) -> None:
        if max_queue_size is not None and max_queue_size < 1:
            raise ValueError("max_queue_size must be >= 1 or None")
        self._cv = threading.Condition()
        self._queue: list[_Ticket] = []  # index 0 holds the lock once started
        self._seq = 0
        self._max_queue_size = max_queue_size

    @property
    def max_queue_size(self) -> int | None:
        """Maximum number of running + waiting jobs allowed in the queue (``None`` = unbounded)."""
        return self._max_queue_size

    # -- submission ---------------------------------------------------------

    def submit(self, job_id: str, kind: str, label: str = "") -> _Ticket:
        """Take a place in line. Call this from the request thread, before the worker starts."""
        with self._cv:
            if self._max_queue_size is not None and len(self._queue) >= self._max_queue_size:
                raise QueueFullError(
                    f"Job queue is full ({len(self._queue)}/{self._max_queue_size})"
                )
            self._seq += 1
            ticket = _Ticket(job_id, kind, label or kind, self._seq)
            self._queue.append(ticket)
            self._cv.notify_all()
            return ticket

    def position(self, ticket: _Ticket) -> int:
        """0 once running, otherwise how many jobs are still ahead of it."""
        with self._cv:
            try:
                return self._queue.index(ticket)
            except ValueError:
                return 0

    # -- the lock itself ----------------------------------------------------

    def __call__(self, ticket: _Ticket) -> "_Holder":
        return _Holder(self, ticket)

    def _acquire(self, ticket: _Ticket) -> bool:
        with self._cv:
            while not ticket.dropped and ticket in self._queue and self._queue[0] is not ticket:
                self._cv.wait()
            if ticket.dropped or ticket not in self._queue:
                return False
            ticket.started_at = time.time()
            return True

    def _release(self, ticket: _Ticket) -> None:
        with self._cv:
            if ticket in self._queue:
                self._queue.remove(ticket)
            self._cv.notify_all()

    def drop(self, ticket: _Ticket) -> None:
        """Give up a place without ever running (submission failed, or cancelled while queued)."""
        with self._cv:
            if ticket.started_at is not None:
                return  # The current holder releases its own slot on exit.
            ticket.dropped = True
            if ticket in self._queue:
                self._queue.remove(ticket)
            self._cv.notify_all()

    # -- introspection ------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        with self._cv:
            entries = [
                {
                    "job_id": t.job_id,
                    "kind": t.kind,
                    "label": t.label,
                    "seq": t.seq,
                    "position": idx,
                    "state": "running" if idx == 0 and t.started_at else "queued",
                    "waiting_sec": round(now - t.submitted_at, 1),
                    "running_sec": round(now - t.started_at, 1) if t.started_at else None,
                }
                for idx, t in enumerate(self._queue)
            ]
        running = [e for e in entries if e["state"] == "running"]
        return {
            "running": running[0] if running else None,
            "queued": [e for e in entries if e["state"] == "queued"],
            "total": len(entries),
        }


class _Holder:
    """Context manager returned by ``lock(ticket)``."""

    __slots__ = ("_lock", "_ticket", "acquired")

    def __init__(self, lock: FifoJobLock, ticket: _Ticket) -> None:
        self._lock = lock
        self._ticket = ticket
        self.acquired = False

    def __enter__(self) -> _Ticket:
        self.acquired = self._lock._acquire(self._ticket)
        return self._ticket

    def __exit__(self, *exc: Any) -> None:
        if self.acquired:
            self._lock._release(self._ticket)
