"""Small test helpers (test code; stage 2's tests/ package is not installed)."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from parking_admin.models import AdminDecision
from parking_bot.db import NewReservation

from parking_mcp.models import ReservationEntry

FIXED_NOW = datetime(2030, 1, 7, 10, 0)  # Monday, naive car-park time
START = datetime(2030, 1, 8, 9, 0)
BERLIN = ZoneInfo("Europe/Berlin")
PLATE = "AB-123-CD"
EXAMPLE_LINE = (
    "John Smith | AB-123-CD | 2030-01-08 09:00 - 2030-01-08 17:00 | 2030-01-07 10:05:12+01:00"
)


class FakeClock:
    def __init__(self, now: datetime = FIXED_NOW) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


def entry(rid: int = 7, *, name: str = "John Smith", plate: str = PLATE, **changes):
    values = {
        "reservation_id": rid,
        "name": name,
        "car_number": plate,
        "period_start": datetime(2030, 1, 8, 9, 0, tzinfo=BERLIN),
        "period_end": datetime(2030, 1, 8, 17, 0, tzinfo=BERLIN),
        "approved_at": datetime(2030, 1, 7, 10, 5, 12, tzinfo=BERLIN),
    }
    values.update(changes)
    return ReservationEntry(**values)


def reserve(
    repository,
    *,
    first: str = "John",
    last: str = "Smith",
    plate: str = PLATE,
    start: datetime = START,
    hours: int = 8,
    thread: str = "t1",
    now: datetime = FIXED_NOW,
):
    """A pending reservation as stage 1 stores it."""
    request = NewReservation(first, last, plate, start, start + timedelta(hours=hours))
    return repository.create_reservation(request, thread, now=now)


def approve(service, rid: int, decision: str = "approve"):
    return service.decide(
        AdminDecision(
            reservation_id=rid,
            decision="approve" if decision == "approve" else "reject",
            decided_by="test",
            source="rest",
        )
    )
