"""SQLAlchemy ORM models for the dynamic (frequently changing) parking data."""

from __future__ import annotations

import enum
from datetime import datetime, time
from decimal import Decimal

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Time,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class SpaceType(enum.StrEnum):
    STANDARD = "standard"
    EV = "ev"
    DISABLED = "disabled"


class ReservationStatus(enum.StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


#: Statuses that occupy a space for availability purposes.
BLOCKING_STATUSES = (ReservationStatus.PENDING, ReservationStatus.APPROVED)


def _enum_column(enum_cls: type[enum.Enum]) -> Enum:
    # Store the lowercase *values* (not member names) so seed.sql stays readable.
    return Enum(
        enum_cls,
        values_callable=lambda members: [m.value for m in members],
        native_enum=False,
        validate_strings=True,
        length=16,
    )


class Base(DeclarativeBase):
    pass


class Space(Base):
    __tablename__ = "spaces"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    level: Mapped[str] = mapped_column(String(8))
    type: Mapped[SpaceType] = mapped_column(_enum_column(SpaceType), index=True)
    # False => out of service (maintenance), never offered for reservations.
    is_available: Mapped[bool] = mapped_column(Boolean, default=True)

    reservations: Mapped[list[Reservation]] = relationship(back_populates="space")


class Price(Base):
    __tablename__ = "prices"

    space_type: Mapped[SpaceType] = mapped_column(_enum_column(SpaceType), primary_key=True)
    hourly: Mapped[Decimal] = mapped_column(Numeric(8, 2, asdecimal=True))
    daily: Mapped[Decimal] = mapped_column(Numeric(8, 2, asdecimal=True))
    currency: Mapped[str] = mapped_column(String(3), default="EUR")


class WorkingHours(Base):
    __tablename__ = "working_hours"
    __table_args__ = (CheckConstraint("day_of_week BETWEEN 0 AND 6", name="ck_day_of_week"),)

    day_of_week: Mapped[int] = mapped_column(Integer, primary_key=True)  # 0 = Monday
    open_time: Mapped[time] = mapped_column(Time)
    close_time: Mapped[time] = mapped_column(Time)


class Reservation(Base):
    __tablename__ = "reservations"
    __table_args__ = (
        CheckConstraint('start < "end"', name="ck_reservation_period"),
        Index("ix_reservation_space_period", "space_id", "start", "end"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    first_name: Mapped[str] = mapped_column(String(64))
    last_name: Mapped[str] = mapped_column(String(64))
    car_plate: Mapped[str] = mapped_column(String(16), index=True)
    space_id: Mapped[str] = mapped_column(ForeignKey("spaces.id"))
    start: Mapped[datetime] = mapped_column(DateTime)
    end: Mapped[datetime] = mapped_column(DateTime)
    status: Mapped[ReservationStatus] = mapped_column(
        _enum_column(ReservationStatus), default=ReservationStatus.PENDING, index=True
    )
    thread_id: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    # Administrator decision (stage 2). Nullable so older databases upgrade in place
    # (see ``session.ensure_columns``).
    decided_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    decided_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    decision_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    #: when the customer was told about the decision (delivered exactly once)
    user_notified_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    space: Mapped[Space] = relationship(back_populates="reservations")
