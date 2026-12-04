"""``RecordingGateway``: how the graph's ``record_reservation`` node stores a booking.

The stage 3 export outbox + the MCP server's journal stay the single owner of
"exactly once": every gateway goes through the *same* outbox row as the admin
worker, so the graph node is a bounded fast path, never a second writer.

* ``InlineRecordingGateway`` (``serve``): enqueue (idempotent) -> claim *this* row
  (lease CAS) -> write through the stage 3 exporter/MCP client in a worker thread,
  waiting at most ``wait_s``. If the worker holds the row, poll the outbox until it is
  final or the wait is over. A late write still lands in the outbox (no loss).
* ``OutboxRecordingGateway`` (embedded chat): enqueue and poll only - the MCP key
  never enters a customer-facing process; the admin worker writes.
* ``DisabledRecordingGateway`` (``MCP_EXPORT_MODE=off``): stage 2 behaviour.

Gateways never raise: any exception becomes ``failed`` with the exception *type* as
code (the approval is already committed; the outbox keeps retrying).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from parking_bot.reservation import Clock
from parking_mcp.exporter import ExportAttempt, ReservationExporter, error_code
from parking_mcp.outbox import FAILED, SKIPPED, WRITTEN, Export, ExportStore

from parking_pipeline.config import PipelineSettings, RecordMode
from parking_pipeline.state import RecordingState, RecordingStatus, RecordVia

logger = logging.getLogger(__name__)
Monotonic = Callable[[], float]
Sleep = Callable[[float], None]


@dataclass(frozen=True, slots=True)
class RecordingOutcome:
    status: RecordingStatus
    reservation_id: int
    via: RecordVia
    error_code: str | None = None
    wrote: bool = False

    def to_state(self, at: datetime) -> RecordingState:
        return {
            "status": self.status,
            "reservation_id": self.reservation_id,
            "via": self.via,
            "wrote": self.wrote,
            "error_code": self.error_code,
            "at": at.isoformat(timespec="seconds"),
        }


class RecordingGateway(Protocol):
    mode: RecordVia

    def record(self, reservation_id: int) -> RecordingOutcome: ...

    def close(self) -> None: ...


def map_attempt(attempt: ExportAttempt) -> RecordingStatus:
    """Exporter attempt -> graph status (``busy`` is resolved by polling first)."""
    if attempt.status in ("written", "duplicate", "skipped", "failed"):
        return attempt.status
    return "deferred"


def outcome_of_row(row: Export | None, rid: int, via: RecordVia) -> RecordingOutcome | None:
    """A *final* outbox row as an outcome (``None`` while the row is still open)."""
    if row is None:
        return None
    if row.status == WRITTEN:
        status: RecordingStatus = "duplicate" if row.outcome == "duplicate" else "written"
        return RecordingOutcome(status, rid, via)
    if row.status == SKIPPED:
        return RecordingOutcome("skipped", rid, via)
    return None


class _PollingGateway:
    """Shared ``enqueue`` + bounded polling of one outbox row."""

    mode: RecordVia

    def __init__(
        self,
        store: ExportStore,
        clock: Clock,
        *,
        wait_s: float,
        poll_s: float = 0.1,
        sleep: Sleep = time.sleep,
        monotonic: Monotonic = time.monotonic,
    ) -> None:
        self.store = store
        self.clock = clock
        self.wait_s = wait_s
        self.poll_s = poll_s
        self.sleep = sleep
        self.monotonic = monotonic

    def _poll(self, rid: int, deadline: float) -> RecordingOutcome:
        while True:
            row = self.store.get(rid)
            final = outcome_of_row(row, rid, self.mode)
            if final is not None:
                return final
            if self.monotonic() >= deadline:
                code = error_code(row) if row is not None else "not_queued"
                status: RecordingStatus = (
                    "failed" if row is not None and row.status == FAILED else "deferred"
                )
                return RecordingOutcome(status, rid, self.mode, code)
            self.sleep(self.poll_s)

    def _failed(self, rid: int, exc: BaseException) -> RecordingOutcome:
        logger.error("Recording of #%d failed: %s", rid, type(exc).__name__)
        return RecordingOutcome("failed", rid, self.mode, type(exc).__name__)

    def close(self) -> None:
        """Nothing to release."""


class OutboxRecordingGateway(_PollingGateway):
    mode: RecordVia = "outbox"

    def record(self, reservation_id: int) -> RecordingOutcome:
        try:
            deadline = self.monotonic() + self.wait_s
            self.store.enqueue(reservation_id, self.clock())  # False: queued already
            return self._poll(reservation_id, deadline)
        except Exception as exc:
            return self._failed(reservation_id, exc)


class InlineRecordingGateway(_PollingGateway):
    mode: RecordVia = "inline"

    def __init__(
        self,
        exporter: ReservationExporter,
        store: ExportStore,
        clock: Clock,
        *,
        wait_s: float,
        poll_s: float = 0.1,
        workers: int = 4,
        sleep: Sleep = time.sleep,
        monotonic: Monotonic = time.monotonic,
    ) -> None:
        super().__init__(
            store, clock, wait_s=wait_s, poll_s=poll_s, sleep=sleep, monotonic=monotonic
        )
        self.exporter = exporter
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="record")

    def record(self, reservation_id: int) -> RecordingOutcome:
        try:
            deadline = self.monotonic() + self.wait_s
            self.store.enqueue(reservation_id, self.clock())
            future = self._executor.submit(self.exporter.export_one, reservation_id)
            try:
                attempt = future.result(timeout=self.wait_s)
            except FutureTimeout:
                # the write goes on in the background and lands in the outbox
                return self._poll(reservation_id, deadline)
            if attempt.status == "busy":  # the worker holds the row (or back-off runs)
                return self._poll(reservation_id, deadline)
            return RecordingOutcome(
                map_attempt(attempt),
                reservation_id,
                self.mode,
                attempt.error_code,
                wrote=attempt.status in ("written", "duplicate"),
            )
        except Exception as exc:
            return self._failed(reservation_id, exc)

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)


class DisabledRecordingGateway:
    mode: RecordVia = "disabled"

    def record(self, reservation_id: int) -> RecordingOutcome:
        return RecordingOutcome("disabled", reservation_id, self.mode)

    def close(self) -> None:
        """Nothing to release."""


def create_gateway(
    settings: PipelineSettings,
    *,
    exporter: ReservationExporter | None,
    store: ExportStore,
    clock: Clock,
    mode: RecordMode | None = None,
) -> RecordingGateway:
    """The gateway for ``PIPELINE_RECORD_MODE`` (``disabled`` when the export is off)."""
    chosen = mode or settings.pipeline_record_mode
    if settings.mcp_export_mode == "off":
        return DisabledRecordingGateway()
    if chosen == "outbox":
        return OutboxRecordingGateway(
            store,
            clock,
            wait_s=settings.pipeline_record_wait_s,
            poll_s=settings.pipeline_record_poll_s,
        )
    if exporter is None:
        raise ValueError("the inline recording mode needs the exporter (MCP client)")
    return InlineRecordingGateway(
        exporter,
        store,
        clock,
        wait_s=settings.pipeline_record_wait_s,
        poll_s=settings.pipeline_record_poll_s,
        workers=settings.pipeline_record_workers,
    )
