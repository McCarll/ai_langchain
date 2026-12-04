"""Resumer: lets a decision continue the graph without waiting for the customer.

Stage 2 resumes a paused graph lazily, on the customer's next message or notice
poll. In the orchestrator the resumer thread calls ``sync`` for every open
escalation every ``PIPELINE_RESUME_INTERVAL_S``, so ``record_reservation`` runs right
after the approval. Threads that are settled (not paused on that request any more)
are remembered and skipped. Exceptions are logged by type and never stop the loop;
a round that fails, or a thread whose resume keeps failing, makes health ``degraded``.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Protocol

logger = logging.getLogger(__name__)
MAX_SETTLED = 50_000


class Resumable(Protocol):
    def resume_open(self, skip: set[tuple[str, int]] | None = None) -> list[tuple[str, int]]: ...


class ReportsFailures(Protocol):
    #: ``(thread, reservation)`` -> consecutive failed resume attempts
    resume_failures: dict[tuple[str, int], int]


class Resumer:
    def __init__(self, bot: Resumable, *, interval_s: float) -> None:
        self.bot = bot
        self.interval_s = interval_s
        self._settled: set[tuple[str, int]] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.runs = 0
        self.last_run_at: float | None = None
        self.last_error: str | None = None

    def run_once(self) -> int:
        """One round; returns how many threads became settled in it."""
        try:
            settled = self.bot.resume_open(self._settled)
        except Exception as exc:
            self.last_error = type(exc).__name__
            logger.error("Resumer round failed: %s", self.last_error)
            return 0
        if len(self._settled) > MAX_SETTLED:  # bounded memory; a re-sync is a no-op
            self._settled.clear()
        self._settled.update(settled)
        self.runs += 1
        self.last_run_at = time.monotonic()
        self.last_error = None
        return len(settled)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.run_once()
            self._stop.wait(self.interval_s)

    @property
    def failing_threads(self) -> int:
        """Threads whose resume failed in their latest attempt (e.g. a corrupt
        checkpoint): the round goes on, but health reports ``degraded``."""
        failures = getattr(self.bot, "resume_failures", None)
        return len(failures) if isinstance(failures, dict) else 0

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="pipeline-resumer", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
        self._thread = None

    def health(self) -> dict:
        age = None if self.last_run_at is None else round(time.monotonic() - self.last_run_at, 1)
        return {
            "running": self.running,
            "runs": self.runs,
            "last_run_age_s": age,
            "last_error": self.last_error,
            "failing_threads": self.failing_threads,
            "settled": len(self._settled),
        }
