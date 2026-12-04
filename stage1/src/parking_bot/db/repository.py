"""Data-access layer. Returns immutable DTOs, never ORM objects.

Privacy rule enforced here: no method returns another customer's personal data.
Availability is exposed only as counts; reservations are only listed per
``thread_id`` (i.e. per conversation / owner).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time

from sqlalchemy import Select, and_, func, select
from sqlalchemy.orm import Session, sessionmaker

from parking_bot.db.models import (
    BLOCKING_STATUSES,
    Price,
    Reservation,
    ReservationStatus,
    Space,
    SpaceType,
    WorkingHours,
)
from parking_bot.db.session import SQLITE_BEGIN_OPTION
from parking_bot.pricing import Tariff

DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


class ReservationRejectedError(RuntimeError):
    """Base class: the reservation could not be stored (nothing was written)."""


class NoSpaceAvailableError(ReservationRejectedError):
    """Raised when no space of the requested type is free for the period."""


class ReservationLimitError(ReservationRejectedError):
    """Raised when a conversation already holds the maximum of active reservations."""


@dataclass(frozen=True, slots=True)
class OpeningHours:
    day_of_week: int
    open_time: time
    close_time: time

    @property
    def day_name(self) -> str:
        return DAY_NAMES[self.day_of_week]

    def contains(self, moment: time) -> bool:
        return self.open_time <= moment <= self.close_time


@dataclass(frozen=True, slots=True)
class ReservationRecord:
    id: int
    first_name: str
    last_name: str
    car_plate: str
    space_id: str
    space_type: str
    start: datetime
    end: datetime
    status: str
    thread_id: str
    created_at: datetime | None = None
    decided_at: datetime | None = None
    decided_by: str | None = None
    reason: str | None = None
    user_notified_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class NewReservation:
    first_name: str
    last_name: str
    car_plate: str
    start: datetime
    end: datetime
    space_type: SpaceType = SpaceType.STANDARD


def _to_tariff(row: Price) -> Tariff:
    return Tariff(row.space_type.value, row.hourly, row.daily, row.currency)


def _to_record(row: Reservation) -> ReservationRecord:
    return ReservationRecord(
        id=row.id,
        first_name=row.first_name,
        last_name=row.last_name,
        car_plate=row.car_plate,
        space_id=row.space_id,
        space_type=row.space.type.value,
        start=row.start,
        end=row.end,
        status=row.status.value,
        thread_id=row.thread_id,
        created_at=row.created_at,
        decided_at=row.decided_at,
        decided_by=row.decided_by,
        reason=row.decision_reason,
        user_notified_at=row.user_notified_at,
    )


class ParkingRepository:
    """Queries and commands over the parking database."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    @property
    def session_factory(self) -> sessionmaker[Session]:
        """Shared with other repositories on the same database (e.g. the admin one)."""
        return self._session_factory

    def close(self) -> None:
        """Dispose the engine's connection pool (idempotent)."""
        bind = self._session_factory.kw.get("bind")
        if bind is not None:
            bind.dispose()

    @contextmanager
    def _session(self) -> Iterator[Session]:
        with self._session_factory() as session:
            yield session

    # ------------------------------------------------------------------ prices
    def get_tariffs(self) -> list[Tariff]:
        with self._session() as session:
            rows = session.scalars(select(Price).order_by(Price.space_type)).all()
            return [_to_tariff(r) for r in rows]

    def get_tariff(self, space_type: SpaceType) -> Tariff | None:
        with self._session() as session:
            row = session.get(Price, space_type)
            return None if row is None else _to_tariff(row)

    # ------------------------------------------------------------- opening hours
    def get_working_hours(self) -> list[OpeningHours]:
        with self._session() as session:
            rows = session.scalars(select(WorkingHours).order_by(WorkingHours.day_of_week)).all()
            return [OpeningHours(r.day_of_week, r.open_time, r.close_time) for r in rows]

    def get_hours_for(self, day: date) -> OpeningHours | None:
        with self._session() as session:
            row = session.get(WorkingHours, day.weekday())
            return (
                None
                if row is None
                else OpeningHours(row.day_of_week, row.open_time, row.close_time)
            )

    def is_open_at(self, moment: datetime) -> bool:
        hours = self.get_hours_for(moment.date())
        return hours is not None and hours.contains(moment.time())

    # --------------------------------------------------------------- availability
    @staticmethod
    def _free_spaces_query(start: datetime, end: datetime) -> Select:
        overlapping = (
            select(Reservation.space_id)
            .where(
                and_(
                    Reservation.status.in_(BLOCKING_STATUSES),
                    Reservation.start < end,
                    Reservation.end > start,
                )
            )
            .scalar_subquery()
        )
        return select(Space).where(Space.is_available.is_(True), Space.id.not_in(overlapping))

    def count_available(self, start: datetime, end: datetime) -> dict[str, int]:
        """Free spaces per type for the whole ``[start, end)`` period."""
        if end <= start:
            raise ValueError("end must be after start")
        free = self._free_spaces_query(start, end).subquery()
        stmt = select(free.c.type, func.count()).group_by(free.c.type)
        with self._session() as session:
            counts = {stype.value: 0 for stype in SpaceType}
            for stype, count in session.execute(stmt):
                counts[SpaceType(stype).value] = count
            return counts

    def total_spaces(self) -> dict[str, int]:
        stmt = select(Space.type, func.count()).group_by(Space.type)
        with self._session() as session:
            return {SpaceType(t).value: c for t, c in session.execute(stmt)}

    # --------------------------------------------------------------- reservations
    @staticmethod
    def _active_for_thread_query(thread_id: str, now: datetime) -> Select:
        return select(func.count(Reservation.id)).where(
            Reservation.thread_id == thread_id,
            Reservation.status.in_(BLOCKING_STATUSES),
            Reservation.end > now,
        )

    def count_active_for_thread(self, thread_id: str, now: datetime) -> int:
        """Pending/approved reservations of a conversation that have not ended yet."""
        with self._session() as session:
            return int(session.scalar(self._active_for_thread_query(thread_id, now)) or 0)

    def create_reservation(
        self,
        request: NewReservation,
        thread_id: str,
        *,
        max_active_per_thread: int | None = None,
        now: datetime | None = None,
    ) -> ReservationRecord:
        """Atomically pick a free space and store a ``pending`` reservation.

        The availability check and the INSERT run in one write-locked transaction:
        on SQLite the transaction starts with ``BEGIN IMMEDIATE`` (the database write
        lock is taken before the check, so concurrent bookers - threads or processes -
        are serialised); on server databases the candidate ``spaces`` rows of the
        requested type are locked with ``SELECT ... FOR UPDATE`` first, so the check
        that follows sees every reservation committed before the lock was granted.

        Raises ``ReservationLimitError`` if ``max_active_per_thread`` would be exceeded
        and ``NoSpaceAvailableError`` if no space is free.
        """
        with self._session() as session, session.begin():
            session.connection(execution_options={SQLITE_BEGIN_OPTION: "IMMEDIATE"})
            session.execute(  # row locks on server databases; a no-op on SQLite
                select(Space.id)
                .where(Space.type == request.space_type)
                .order_by(Space.id)
                .with_for_update()
            ).all()
            if max_active_per_thread is not None:
                active = session.scalar(
                    self._active_for_thread_query(thread_id, now or request.start)
                )
                if (active or 0) >= max_active_per_thread:
                    raise ReservationLimitError(
                        f"At most {max_active_per_thread} active reservations per conversation"
                    )
            space = session.scalars(
                self._free_spaces_query(request.start, request.end)
                .where(Space.type == request.space_type)
                .order_by(Space.id)
                .limit(1)
            ).first()
            if space is None:
                raise NoSpaceAvailableError(
                    f"No {request.space_type.value} space is free for the requested period"
                )
            row = Reservation(
                first_name=request.first_name,
                last_name=request.last_name,
                car_plate=request.car_plate,
                space_id=space.id,
                start=request.start,
                end=request.end,
                status=ReservationStatus.PENDING,
                thread_id=thread_id,
            )
            if now is not None:  # same (local) clock as the rest of the app, not DB UTC
                row.created_at = now
            session.add(row)
            session.flush()
            session.refresh(row)
            return _to_record(row)

    def list_reservations_for_thread(self, thread_id: str) -> list[ReservationRecord]:
        """Reservations owned by a conversation. Never returns other users' rows."""
        with self._session() as session:
            rows = session.scalars(
                select(Reservation)
                .where(Reservation.thread_id == thread_id)
                .order_by(Reservation.created_at)
            ).all()
            return [_to_record(r) for r in rows]
