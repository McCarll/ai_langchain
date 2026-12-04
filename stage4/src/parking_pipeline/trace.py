"""Read-only trace of one reservation through the pipeline (no new tables).

A join of stage 1 ``reservations``, stage 2 ``escalations`` and stage 3
``reservation_exports``: every stage already stores its timestamps. The trace holds
ids, states and times only - never names or plates (the admin sees those in the
stage 2 views) - and the thread id only as a hash.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any, Literal

from parking_admin.store import EscalationRow
from parking_bot.db.models import Reservation
from parking_mcp.outbox import ExportRow
from sqlalchemy import Select, select
from sqlalchemy.orm import Session, sessionmaker

from parking_pipeline.timing import thread_hash

Stage = Literal[
    "awaiting_admin", "approved_recording", "recorded", "rejected", "timed_out", "unknown"
]
STAGES: tuple[Stage, ...] = (
    "awaiting_admin",
    "approved_recording",
    "recorded",
    "rejected",
    "timed_out",
    "unknown",
)


@dataclass(frozen=True, slots=True)
class ReservationTrace:
    reservation_id: int
    thread_hash: str
    status: str
    created_at: datetime | None
    queued_at: datetime | None
    sent_at: datetime | None
    decided_at: datetime | None
    decided_by: str | None
    timed_out_at: datetime | None
    notified_at: datetime | None
    exported_at: datetime | None
    export_status: str | None
    export_outcome: str | None
    export_writer: str | None
    export_attempts: int
    last_error_code: str | None
    #: who produced the line: ``graph`` (record_reservation) or ``worker`` (outbox);
    #: only known with the chat process's checkpoint (``PipelineChatbot``)
    recorded_by: str | None = None

    @property
    def stage(self) -> Stage:
        if self.status == "pending":
            return "timed_out" if self.timed_out_at is not None else "awaiting_admin"
        if self.status == "rejected":
            return "rejected"
        if self.status == "approved":
            if self.export_status == "written":
                return "recorded"
            if self.export_status in (None, "queued", "failed"):
                return "approved_recording"
        return "unknown"

    def durations(self) -> dict[str, float | None]:
        """Seconds between the lifecycle steps (``None`` when a step has not happened)."""

        def span(a: datetime | None, b: datetime | None) -> float | None:
            return None if a is None or b is None else max(0.0, (b - a).total_seconds())

        return {
            "create_to_decide_s": span(self.created_at, self.decided_at),
            "decide_to_record_s": span(self.decided_at, self.exported_at),
            "create_to_record_s": span(self.created_at, self.exported_at),
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["stage"] = self.stage
        data["durations"] = self.durations()
        for key, value in data.items():
            if isinstance(value, datetime):
                data[key] = value.isoformat(timespec="seconds")
        return data


def _error_code(text: str | None) -> str | None:
    return None if not text else text.split(":", 1)[0].strip()[:32]


def _query() -> Select:
    return (
        select(Reservation, EscalationRow, ExportRow)
        .outerjoin(EscalationRow, EscalationRow.reservation_id == Reservation.id)
        .outerjoin(ExportRow, ExportRow.reservation_id == Reservation.id)
    )


def _trace(
    reservation: Reservation, escalation: EscalationRow | None, export: ExportRow | None
) -> ReservationTrace:
    return ReservationTrace(
        reservation_id=reservation.id,
        thread_hash=thread_hash(reservation.thread_id),
        status=str(getattr(reservation.status, "value", reservation.status)),
        created_at=reservation.created_at,
        queued_at=escalation.queued_at if escalation else None,
        sent_at=escalation.sent_at if escalation else None,
        decided_at=reservation.decided_at,
        decided_by=reservation.decided_by,
        timed_out_at=escalation.timed_out_at if escalation else None,
        notified_at=reservation.user_notified_at,
        exported_at=export.written_at if export and export.status == "written" else None,
        export_status=export.status if export else None,
        export_outcome=export.outcome if export else None,
        export_writer=export.writer if export else None,
        export_attempts=export.attempts if export else 0,
        last_error_code=_error_code(export.last_error) if export else None,
    )


class TraceReader:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    @contextmanager
    def _session(self) -> Iterator[Session]:
        with self._session_factory() as session:
            yield session

    def get(self, reservation_id: int) -> ReservationTrace | None:
        with self._session() as session:
            row = session.execute(_query().where(Reservation.id == reservation_id)).first()
            return None if row is None else _trace(*row)

    def recent(self, limit: int = 50) -> list[ReservationTrace]:
        """Escalated reservations, newest first (seed rows are never escalated)."""
        with self._session() as session:
            rows = session.execute(
                _query()
                .where(EscalationRow.reservation_id.is_not(None))
                .order_by(Reservation.id.desc())
                .limit(limit)
            ).all()
            return [_trace(*row) for row in rows]

    def counts(self, limit: int = 10_000) -> dict[str, int]:
        counts: dict[str, int] = dict.fromkeys(STAGES, 0)
        for trace in self.recent(limit):
            counts[trace.stage] += 1
        return counts

    def open_threads(self, now: datetime, lookback_h: int) -> list[tuple[str, int]]:
        """``(thread_id, reservation_id)`` of *decided* escalations the customer was not
        told about yet, queued within ``lookback_h`` hours: what the resumer resumes.

        Pending (also timed-out) requests are left to the customer's own poll: stage 2
        returns the timeout text from that resume, a background resume would lose it.
        """
        since = now - timedelta(hours=lookback_h)
        with self._session() as session:
            rows = session.execute(
                select(EscalationRow.thread_id, EscalationRow.reservation_id)
                .join(Reservation, Reservation.id == EscalationRow.reservation_id)
                .where(
                    EscalationRow.queued_at >= since,
                    Reservation.decided_at.is_not(None),
                    Reservation.user_notified_at.is_(None),
                )
                .order_by(EscalationRow.queued_at, EscalationRow.reservation_id)
            ).all()
            return [(str(thread), int(rid)) for thread, rid in rows]
