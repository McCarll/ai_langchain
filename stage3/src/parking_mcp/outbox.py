"""Export outbox: which approved reservation still has to reach the reservations file.

Stage-3-owned table ``reservation_exports`` (own ``DeclarativeBase``) in the shared
database, mirroring stage 2's ``EscalationStore``: enqueue is idempotent
(``reservation_id`` is the primary key), every state change is a compare-and-set,
a row is *claimed* with a lease (``next_attempt_at`` moves into the future) before it
is written, so two workers never write the same row at the same time and a worker
that crashed lets the lease run out. Failures back off 2, 4, 8 ... s (capped); after
``max_attempts`` the row is ``failed`` (degraded health) and still retried.

Delivery is at least once; the MCP server's journal makes the *effect* exactly once.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta

from parking_admin.store import MAX_BACKOFF_S, backoff
from parking_bot.db import ReservationStatus, run_schema_transaction
from parking_bot.db.models import Reservation
from parking_bot.db.session import DEMO_THREAD_ID, SQLITE_BEGIN_OPTION
from sqlalchemy import DateTime, Engine, Integer, String, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

QUEUED, WRITTEN, FAILED, SKIPPED = "queued", "written", "failed", "skipped"
STATUSES = (QUEUED, WRITTEN, FAILED, SKIPPED)
#: statuses the dispatcher (re)tries
RETRYING = (QUEUED, FAILED)
EXPORT_LEASE_S = 120


class _Base(DeclarativeBase):
    pass


class ExportRow(_Base):
    __tablename__ = "reservation_exports"

    reservation_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    status: Mapped[str] = mapped_column(String(16), default=QUEUED, index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    outcome: Mapped[str | None] = mapped_column(String(16), nullable=True)
    writer: Mapped[str | None] = mapped_column(String(16), nullable=True)
    queued_at: Mapped[datetime] = mapped_column(DateTime)
    next_attempt_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    written_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_error: Mapped[str | None] = mapped_column(String(255), nullable=True)


@dataclass(frozen=True, slots=True)
class Export:
    reservation_id: int
    status: str
    attempts: int
    outcome: str | None
    writer: str | None
    queued_at: datetime
    next_attempt_at: datetime | None
    written_at: datetime | None
    last_error: str | None


def _to_dto(row: ExportRow) -> Export:
    return Export(
        reservation_id=row.reservation_id,
        status=row.status,
        attempts=row.attempts,
        outcome=row.outcome,
        writer=row.writer,
        queued_at=row.queued_at,
        next_attempt_at=row.next_attempt_at,
        written_at=row.written_at,
        last_error=row.last_error,
    )


class ExportStore:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    @staticmethod
    def ensure_schema(engine: Engine) -> None:
        """Create the table (idempotent, safe when processes start in parallel)."""
        run_schema_transaction(engine, _Base.metadata.create_all)

    @contextmanager
    def _tx(self, *, immediate: bool = False) -> Iterator[Session]:
        """One transaction; ``immediate``: take the write lock before the first read.

        A read-then-write transaction must be ``immediate`` on SQLite: a deferred one
        that read a WAL snapshot and then writes after another connection committed
        fails at once with ``database is locked`` (SQLITE_BUSY_SNAPSHOT, for which
        the busy handler is not used). Same mechanism as stage 1's
        ``create_reservation`` and ``run_schema_transaction``; other dialects lock
        the row with ``FOR UPDATE`` instead (the option is ignored there).
        """
        with self._session_factory() as session, session.begin():
            if immediate:
                session.connection(execution_options={SQLITE_BEGIN_OPTION: "IMMEDIATE"})
            yield session

    def _cas(self, reservation_id: int, *conditions, **values) -> bool:
        with self._tx() as session:
            result = session.execute(
                update(ExportRow)
                .where(ExportRow.reservation_id == reservation_id, *conditions)
                .values(**values)
            )
            return bool(getattr(result, "rowcount", 0))

    # ---------------------------------------------------------------- enqueue
    def enqueue(self, reservation_id: int, now: datetime) -> bool:
        """Queue an approved reservation; ``False`` if it was queued before."""
        try:
            with self._tx() as session:
                session.add(ExportRow(reservation_id=reservation_id, status=QUEUED, queued_at=now))
        except IntegrityError:
            return False
        return True

    def get(self, reservation_id: int) -> Export | None:
        with self._session_factory() as session:
            row = session.get(ExportRow, reservation_id)
            return None if row is None else _to_dto(row)

    # --------------------------------------------------------------- dispatch
    def claim_due(
        self, now: datetime, *, limit: int = 10, lease_s: int = EXPORT_LEASE_S
    ) -> list[Export]:
        """Claim rows due for a (re)try, oldest first; each row goes to one caller."""
        with self._session_factory() as session:
            rows = session.scalars(
                select(ExportRow)
                .where(
                    ExportRow.status.in_(RETRYING),
                    ExportRow.next_attempt_at.is_(None) | (ExportRow.next_attempt_at <= now),
                )
                .order_by(ExportRow.queued_at, ExportRow.reservation_id)
                .limit(limit)
            ).all()
            candidates = [_to_dto(r) for r in rows]
        lease_until = now + timedelta(seconds=lease_s)
        claimed = []
        for export in candidates:
            unchanged = (
                ExportRow.next_attempt_at.is_(None)
                if export.next_attempt_at is None
                else ExportRow.next_attempt_at == export.next_attempt_at
            )
            if self._cas(
                export.reservation_id,
                ExportRow.status.in_(RETRYING),
                unchanged,
                next_attempt_at=lease_until,
            ):
                claimed.append(export)
        return claimed

    def claim(
        self, reservation_id: int, now: datetime, *, lease_s: int = EXPORT_LEASE_S
    ) -> Export | None:
        """Claim one row (same lease CAS as ``claim_due``); ``None`` if it is not due.

        Not due = unknown id, already final (written/skipped), leased by another
        worker or waiting for its retry back-off. Used by stage 4's graph node, which
        writes the reservation it just saw approved instead of the oldest due row.
        """
        with self._session_factory() as session:
            row = session.scalars(
                select(ExportRow).where(
                    ExportRow.reservation_id == reservation_id,
                    ExportRow.status.in_(RETRYING),
                    ExportRow.next_attempt_at.is_(None) | (ExportRow.next_attempt_at <= now),
                )
            ).first()
            export = None if row is None else _to_dto(row)
        if export is None:
            return None
        unchanged = (
            ExportRow.next_attempt_at.is_(None)
            if export.next_attempt_at is None
            else ExportRow.next_attempt_at == export.next_attempt_at
        )
        claimed = self._cas(
            reservation_id,
            ExportRow.status.in_(RETRYING),
            unchanged,
            next_attempt_at=now + timedelta(seconds=lease_s),
        )
        return export if claimed else None

    def mark_written(self, reservation_id: int, outcome: str, writer: str, now: datetime) -> bool:
        return self._cas(
            reservation_id,
            ExportRow.status.in_(RETRYING),
            status=WRITTEN,
            outcome=outcome,
            writer=writer,
            written_at=now,
            next_attempt_at=None,
            attempts=ExportRow.attempts + 1,
            last_error=None,
        )

    def mark_failed(
        self,
        reservation_id: int,
        error: str,
        now: datetime,
        *,
        max_attempts: int,
        max_backoff_s: int = MAX_BACKOFF_S,
        permanent: bool = False,
    ) -> str | None:
        """Record a failed write and schedule the retry; returns the new status.

        ``permanent`` errors (bad data, conflict, integrity) are ``failed`` at once and
        retried only at the capped interval, so an operator fix heals them.
        """
        with self._tx(immediate=True) as session:
            row = session.get(ExportRow, reservation_id, with_for_update=True)
            if row is None or row.status not in RETRYING:
                return None
            row.attempts += 1
            row.last_error = error[:255]
            if permanent or row.attempts >= max_attempts:
                row.status = FAILED
            delay = timedelta(seconds=max_backoff_s) if permanent else None
            row.next_attempt_at = now + (delay or backoff(row.attempts, max_backoff_s))
            return row.status

    def mark_skipped(self, reservation_id: int, reason: str, now: datetime) -> bool:
        """The reservation is no longer approved (e.g. cancelled): nothing is written."""
        return self._cas(
            reservation_id,
            ExportRow.status.in_(RETRYING),
            status=SKIPPED,
            next_attempt_at=None,
            written_at=now,
            last_error=reason[:255],
        )

    def requeue(self, reservation_id: int) -> bool:
        """Try again now (``parking-mcp retry`` / ``POST /admin/exports/{id}/retry``)."""
        return self._cas(
            reservation_id,
            ExportRow.status.in_((QUEUED, FAILED, SKIPPED)),
            status=QUEUED,
            attempts=0,
            next_attempt_at=None,
            last_error=None,
        )

    # ------------------------------------------------------------------ views
    def counts(self) -> dict[str, int]:
        with self._session_factory() as session:
            counts = dict.fromkeys(STATUSES, 0)
            stmt = select(ExportRow.status, func.count()).group_by(ExportRow.status)
            for status, count in session.execute(stmt):
                counts[status] = count
            return counts

    def oldest_queued_age(self, now: datetime) -> int | None:
        """Seconds the oldest not-yet-written row has been waiting (``None``: none)."""
        with self._session_factory() as session:
            oldest = session.scalar(
                select(func.min(ExportRow.queued_at)).where(ExportRow.status.in_(RETRYING))
            )
        return None if oldest is None else max(0, int((now - oldest).total_seconds()))

    def list_recent(self, limit: int = 50) -> list[Export]:
        with self._session_factory() as session:
            rows = session.scalars(
                select(ExportRow)
                .order_by(ExportRow.queued_at.desc(), ExportRow.reservation_id.desc())
                .limit(limit)
            ).all()
            return [_to_dto(r) for r in rows]

    def find_unexported(self, since: datetime, *, limit: int = 500) -> list[int]:
        """Approved (by a human decision) reservations missing from the outbox.

        Seed rows (``thread_id == "seed"``, approved without ``decided_at``) and
        decisions older than ``since`` are excluded (no surprise mass export).
        """
        exported = select(ExportRow.reservation_id)
        with self._session_factory() as session:
            ids = session.scalars(
                select(Reservation.id)
                .where(
                    Reservation.status == ReservationStatus.APPROVED,
                    Reservation.decided_at.is_not(None),
                    Reservation.decided_at >= since,
                    Reservation.thread_id != DEMO_THREAD_ID,
                    Reservation.id.not_in(exported),
                )
                .order_by(Reservation.decided_at, Reservation.id)
                .limit(limit)
            ).all()
            return list(ids)
