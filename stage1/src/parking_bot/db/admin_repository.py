"""Privileged reservation queries for the administrator (stage 2).

Kept separate from ``ParkingRepository`` on purpose: the customer-facing chatbot and
its LLM tools only ever receive ``ParkingRepository``, which never returns another
customer's data. This class reads and changes *any* reservation and must only be
wired into authenticated admin channels.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from parking_bot.db.models import Reservation, ReservationStatus
from parking_bot.db.repository import ReservationRecord, _to_record
from parking_bot.db.session import SQLITE_BEGIN_OPTION

DECISIONS = (ReservationStatus.APPROVED, ReservationStatus.REJECTED)
MAX_DECIDED_BY = 64
MAX_REASON = 255


class ReservationNotFoundError(LookupError):
    """No reservation with that id."""


class ReservationStateError(RuntimeError):
    """The reservation is no longer pending (decided differently, cancelled, conflict)."""

    #: ``current`` value used when approving would double-book a space
    CONFLICT = "conflict"

    def __init__(self, current: str) -> None:
        self.current = current
        super().__init__(f"reservation {self.describe()}")

    def describe(self) -> str:
        """Human-readable state, e.g. ``is approved``."""
        if self.current == self.CONFLICT:
            return "overlaps an approved booking of the same space"
        return f"is {self.current}"


class ReservationExpiredError(RuntimeError):
    """Approving a reservation whose period has already ended."""


@dataclass(frozen=True, slots=True)
class DecisionResult:
    record: ReservationRecord
    #: False => idempotent replay of a decision that was already recorded
    applied: bool


class ReservationAdminRepository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    @contextmanager
    def _session(self) -> Iterator[Session]:
        with self._session_factory() as session:
            yield session

    def get(self, reservation_id: int) -> ReservationRecord | None:
        with self._session() as session:
            row = session.get(Reservation, reservation_id)
            return None if row is None else _to_record(row)

    def list_by_status(
        self, status: ReservationStatus = ReservationStatus.PENDING, *, limit: int = 50
    ) -> list[ReservationRecord]:
        """Reservations with ``status``, oldest first."""
        with self._session() as session:
            rows = session.scalars(
                select(Reservation)
                .where(Reservation.status == status)
                .order_by(Reservation.created_at, Reservation.id)
                .limit(limit)
            ).all()
            return [_to_record(r) for r in rows]

    def decide(
        self,
        reservation_id: int,
        decision: ReservationStatus,
        *,
        decided_by: str,
        reason: str | None = None,
        now: datetime,
    ) -> DecisionResult:
        """Atomically move a ``pending`` reservation to ``approved``/``rejected``.

        Repeating the same decision is a no-op (``applied=False``); a different
        decision on an already decided reservation raises ``ReservationStateError``.
        """
        if decision not in DECISIONS:
            raise ValueError(f"decision must be approved or rejected, not {decision}")
        with self._session() as session, session.begin():
            # Write lock first so two concurrent deciders are serialised (SQLite).
            session.connection(execution_options={SQLITE_BEGIN_OPTION: "IMMEDIATE"})
            row = session.get(Reservation, reservation_id, with_for_update=True)
            if row is None:
                raise ReservationNotFoundError(f"reservation {reservation_id} not found")
            if row.status == decision:
                return DecisionResult(_to_record(row), applied=False)
            if row.status != ReservationStatus.PENDING:
                raise ReservationStateError(row.status.value)
            if decision == ReservationStatus.APPROVED:
                if row.end <= now:
                    raise ReservationExpiredError(f"reservation {reservation_id} has ended")
                if self._approved_overlap_exists(session, row):
                    raise ReservationStateError(ReservationStateError.CONFLICT)
            row.status = decision
            row.decided_at = now
            row.decided_by = decided_by[:MAX_DECIDED_BY]
            row.decision_reason = reason[:MAX_REASON] if reason else None
            session.flush()
            return DecisionResult(_to_record(row), applied=True)

    @staticmethod
    def _approved_overlap_exists(session: Session, row: Reservation) -> bool:
        """Defensive: booking already prevents overlaps, but data can be edited by hand."""
        clash = session.scalar(
            select(Reservation.id)
            .where(
                Reservation.id != row.id,
                Reservation.space_id == row.space_id,
                Reservation.status == ReservationStatus.APPROVED,
                Reservation.start < row.end,
                Reservation.end > row.start,
            )
            .limit(1)
        )
        return clash is not None

    def mark_user_notified(self, reservation_id: int, now: datetime) -> bool:
        """Compare-and-set: ``True`` only for the first caller (deliver exactly once)."""
        with self._session() as session, session.begin():
            result = session.execute(
                update(Reservation)
                .where(
                    Reservation.id == reservation_id,
                    Reservation.decided_at.is_not(None),
                    Reservation.user_notified_at.is_(None),
                )
                .values(user_notified_at=now)
            )
            return bool(getattr(result, "rowcount", 0))

    def list_unnotified_decided_for_thread(self, thread_id: str) -> list[ReservationRecord]:
        """Decided reservations of one conversation the customer has not been told about."""
        with self._session() as session:
            rows = session.scalars(
                select(Reservation)
                .where(
                    Reservation.thread_id == thread_id,
                    Reservation.decided_at.is_not(None),
                    Reservation.user_notified_at.is_(None),
                )
                .order_by(Reservation.decided_at, Reservation.id)
            ).all()
            return [_to_record(r) for r in rows]
