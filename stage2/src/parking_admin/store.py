"""Escalation outbox: which reservation was handed to the administrator, and how.

Stage-2-owned table (own ``DeclarativeBase``) in the same database as the
reservations, so the chat process and the admin process communicate only through
SQL. Enqueueing is idempotent (``reservation_id`` is the primary key), every state
change is a compare-and-set, and stored error texts are secret-redacted.

Delivery to the admin channel is *at least once*: a row is claimed with a lease
(``next_attempt_at`` moves into the future) before it is sent, so a second worker
does not pick it up, and a worker that crashed between sending and ``mark_sent``
lets the lease run out and the request is sent again.

Send failures back off exponentially (capped); a request is never given up while it
is pending. After ``max_attempts`` consecutive failures it is marked ``failed``
(reported as *degraded* by ``/health``) but still retried at the capped interval.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta

from parking_bot.db import run_schema_transaction
from parking_bot.db.session import SQLITE_BEGIN_OPTION
from sqlalchemy import DateTime, Engine, Integer, String, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

QUEUED, SENT, FAILED = "queued", "sent", "failed"
#: statuses the dispatcher (re)tries
RETRYING = (QUEUED, FAILED)
MAX_BACKOFF_S = 60
#: how long a claimed row is reserved for the worker that is sending it
SEND_LEASE_S = 120


class _Base(DeclarativeBase):
    pass


class EscalationRow(_Base):
    __tablename__ = "escalations"

    reservation_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    thread_id: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(16), default=QUEUED, index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    channel: Mapped[str | None] = mapped_column(String(32), nullable=True)
    external_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    queued_at: Mapped[datetime] = mapped_column(DateTime)
    next_attempt_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    sent_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    reminder_sent_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    timed_out_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_error: Mapped[str | None] = mapped_column(String(255), nullable=True)


@dataclass(frozen=True, slots=True)
class Escalation:
    reservation_id: int
    thread_id: str
    status: str
    attempts: int
    channel: str | None
    external_id: str | None
    queued_at: datetime
    sent_at: datetime | None
    reminder_sent_at: datetime | None
    timed_out_at: datetime | None
    last_error: str | None


def _to_dto(row: EscalationRow) -> Escalation:
    return Escalation(
        reservation_id=row.reservation_id,
        thread_id=row.thread_id,
        status=row.status,
        attempts=row.attempts,
        channel=row.channel,
        external_id=row.external_id,
        queued_at=row.queued_at,
        sent_at=row.sent_at,
        reminder_sent_at=row.reminder_sent_at,
        timed_out_at=row.timed_out_at,
        last_error=row.last_error,
    )


def backoff(attempts: int, max_s: int = MAX_BACKOFF_S) -> timedelta:
    """2, 4, 8 ... seconds, capped at ``max_s``."""
    return timedelta(seconds=min(2 ** min(attempts, 30), max_s))


class EscalationStore:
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
                update(EscalationRow)
                .where(EscalationRow.reservation_id == reservation_id, *conditions)
                .values(**values)
            )
            return bool(getattr(result, "rowcount", 0))

    # ----------------------------------------------------------------- enqueue
    def enqueue(self, reservation_id: int, thread_id: str, now: datetime) -> bool:
        """Queue a request for the admin; ``False`` if it was queued before."""
        try:
            with self._tx() as session:
                session.add(
                    EscalationRow(
                        reservation_id=reservation_id,
                        thread_id=thread_id,
                        status=QUEUED,
                        attempts=0,
                        queued_at=now,
                    )
                )
        except IntegrityError:
            return False
        return True

    def get(self, reservation_id: int) -> Escalation | None:
        with self._session_factory() as session:
            row = session.get(EscalationRow, reservation_id)
            return None if row is None else _to_dto(row)

    # ---------------------------------------------------------------- dispatch
    def claim_queued(
        self, now: datetime, *, limit: int = 10, lease_s: int = SEND_LEASE_S
    ) -> list[Escalation]:
        """Claim rows due for a (re)send, oldest first; each row goes to one caller."""
        with self._session_factory() as session:
            rows = session.scalars(
                select(EscalationRow)
                .where(
                    EscalationRow.status.in_(RETRYING),
                    (EscalationRow.next_attempt_at.is_(None))
                    | (EscalationRow.next_attempt_at <= now),
                )
                .order_by(EscalationRow.queued_at, EscalationRow.reservation_id)
                .limit(limit)
            ).all()
            candidates = [_to_dto(r) for r in rows]
            due = {r.reservation_id: r.next_attempt_at for r in rows}
        lease_until = now + timedelta(seconds=lease_s)
        claimed = []
        for escalation in candidates:
            previous = due[escalation.reservation_id]
            unchanged = (
                EscalationRow.next_attempt_at.is_(None)
                if previous is None
                else EscalationRow.next_attempt_at == previous
            )
            if self._cas(
                escalation.reservation_id,
                EscalationRow.status.in_(RETRYING),
                unchanged,
                next_attempt_at=lease_until,
            ):
                claimed.append(escalation)
        return claimed

    def mark_sent(
        self, reservation_id: int, channel: str, external_id: str | None, now: datetime
    ) -> bool:
        return self._cas(
            reservation_id,
            EscalationRow.status.in_(RETRYING),
            status=SENT,
            channel=channel,
            external_id=external_id,
            sent_at=now,
            next_attempt_at=None,
            attempts=EscalationRow.attempts + 1,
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
    ) -> str | None:
        """Record a failed send and schedule the retry; returns the new status.

        ``queued``: retry after the back-off; ``failed``: ``max_attempts`` reached,
        the request is reported as degraded and still retried every ``max_backoff_s``.
        """
        with self._tx(immediate=True) as session:
            row = session.get(EscalationRow, reservation_id, with_for_update=True)
            if row is None or row.status not in RETRYING:
                return None
            row.attempts += 1
            row.last_error = error[:255]
            if row.attempts >= max_attempts:
                row.status = FAILED
            row.next_attempt_at = now + backoff(row.attempts, max_backoff_s)
            return row.status

    def requeue(self, reservation_id: int) -> bool:
        """Send the request again (``POST .../resend``)."""
        return self._cas(
            reservation_id, status=QUEUED, attempts=0, next_attempt_at=None, last_error=None
        )

    # ------------------------------------------------------------------- sweep
    def list_for_reminder(self, now: datetime, after_s: int) -> list[Escalation]:
        with self._session_factory() as session:
            rows = session.scalars(
                select(EscalationRow).where(
                    EscalationRow.status == SENT,
                    EscalationRow.reminder_sent_at.is_(None),
                    EscalationRow.timed_out_at.is_(None),
                    EscalationRow.queued_at <= now - timedelta(seconds=after_s),
                )
            ).all()
            return [_to_dto(r) for r in rows]

    def mark_reminded(self, reservation_id: int, now: datetime) -> bool:
        return self._cas(
            reservation_id, EscalationRow.reminder_sent_at.is_(None), reminder_sent_at=now
        )

    def list_timed_out_candidates(self, now: datetime, timeout_s: int) -> list[Escalation]:
        with self._session_factory() as session:
            rows = session.scalars(
                select(EscalationRow).where(
                    EscalationRow.timed_out_at.is_(None),
                    EscalationRow.queued_at <= now - timedelta(seconds=timeout_s),
                )
            ).all()
            return [_to_dto(r) for r in rows]

    def mark_timed_out(self, reservation_id: int, now: datetime) -> bool:
        return self._cas(reservation_id, EscalationRow.timed_out_at.is_(None), timed_out_at=now)

    def counts(self) -> dict[str, int]:
        with self._session_factory() as session:
            counts = {QUEUED: 0, SENT: 0, FAILED: 0}
            stmt = select(EscalationRow.status, func.count()).group_by(EscalationRow.status)
            for status, count in session.execute(stmt):
                counts[status] = count
            return counts
