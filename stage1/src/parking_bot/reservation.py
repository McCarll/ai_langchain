"""Reservation slot filling: draft model, LLM extraction schema and validation rules."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, field_validator

from parking_bot.db import NewReservation, ParkingRepository, SpaceType

Clock = Callable[[], datetime]

REQUIRED_FIELDS = ("first_name", "last_name", "car_plate", "start", "end")
FIELD_LABELS = {
    "first_name": "first name",
    "last_name": "surname",
    "car_plate": "car number (licence plate)",
    "start": "reservation start (date and time)",
    "end": "reservation end (date and time)",
    "space_type": "space type",
}

_NAME_RE = re.compile(r"^[^\W\d_]+(?:[ '\-][^\W\d_]+)*$")
_PLATE_RE = re.compile(r"^(?=.*\d)(?=.*[A-Z])[A-Z0-9]{1,4}(?:[- ][A-Z0-9]{1,5}){0,2}$")


def make_clock(timezone: str) -> Clock:
    """Clock returning *naive* local time of the car park (DB stores local times)."""
    tz = ZoneInfo(timezone)
    return lambda: datetime.now(tz).replace(tzinfo=None, microsecond=0)


def normalise_plate(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().upper()).replace(" - ", "-")


def to_local_naive(value: datetime, timezone: str) -> datetime:
    """Naive local wall-clock time, truncated to the minute.

    Naive input is assumed to already be local time of the car park (that is what the
    extraction prompt asks for); aware input is converted.
    """
    if value.tzinfo is None:
        return value.replace(second=0, microsecond=0)
    return value.astimezone(ZoneInfo(timezone)).replace(tzinfo=None, second=0, microsecond=0)


def local_time_problem(value: datetime, timezone: str) -> str | None:
    """``"nonexistent"`` / ``"ambiguous"`` for wall-clock times broken by a DST switch."""
    tz = ZoneInfo(timezone)
    first, second = value.replace(tzinfo=tz, fold=0), value.replace(tzinfo=tz, fold=1)
    roundtrip = first.astimezone(UTC).astimezone(tz).replace(tzinfo=None)
    if roundtrip != value.replace(tzinfo=None):
        return "nonexistent"
    if first.utcoffset() != second.utcoffset():
        return "ambiguous"
    return None


class ReservationExtraction(BaseModel):
    """What the LLM extracts from the latest user turn (only new/changed values)."""

    first_name: str | None = Field(default=None, description="Customer first name")
    last_name: str | None = Field(default=None, description="Customer surname / last name")
    car_plate: str | None = Field(default=None, description="Car licence plate, e.g. AB-1234")
    start: datetime | None = Field(
        default=None, description="Reservation start as ISO-8601 local datetime"
    )
    end: datetime | None = Field(
        default=None, description="Reservation end as ISO-8601 local datetime"
    )
    space_type: SpaceType | None = Field(
        default=None, description="standard, ev (electric charging) or disabled (accessible)"
    )
    confirmation: bool | None = Field(
        default=None,
        description="True if the user confirms the shown summary, False if they decline or "
        "want changes, null if not answering a confirmation question.",
    )
    cancel: bool = Field(default=False, description="True if the user wants to abort booking.")

    def field_updates(self) -> dict:
        return {
            k: v
            for k, v in self.model_dump(include={*REQUIRED_FIELDS, "space_type"}).items()
            if v not in (None, "")
        }


class ReservationDraft(BaseModel):
    """Partially collected reservation, persisted in the graph state as a dict."""

    first_name: str | None = None
    last_name: str | None = None
    car_plate: str | None = None
    start: datetime | None = None
    end: datetime | None = None
    space_type: SpaceType = SpaceType.STANDARD

    @field_validator("first_name", "last_name")
    @classmethod
    def _strip_name(cls, value: str | None) -> str | None:
        if not value or not value.strip():
            return None
        name = value.strip()
        # all-lower/all-upper input gets title case; "McDonald" or "van Dijk" stay as typed
        return name.title() if name.islower() or name.isupper() else name

    @field_validator("car_plate")
    @classmethod
    def _norm_plate(cls, value: str | None) -> str | None:
        return normalise_plate(value) if value and value.strip() else None

    def merge(self, updates: dict) -> ReservationDraft:
        return self.model_validate(self.model_dump() | updates)

    def without(self, fields: set[str]) -> ReservationDraft:
        return self.model_validate(self.model_dump() | dict.fromkeys(fields - {"space_type"}))

    def missing_fields(self) -> list[str]:
        return [f for f in REQUIRED_FIELDS if getattr(self, f) is None]

    @property
    def is_empty(self) -> bool:
        return all(getattr(self, f) is None for f in REQUIRED_FIELDS)

    @property
    def is_complete(self) -> bool:
        return not self.missing_fields()

    def personal_values(self) -> list[str]:
        """The user's own values, allowed to appear unmasked in answers."""
        return [v for v in (self.first_name, self.last_name, self.car_plate) if v]

    def to_state(self) -> dict:
        return self.model_dump(mode="json")

    def to_new_reservation(self) -> NewReservation:
        if not self.is_complete:
            raise ValueError(f"Draft incomplete: missing {self.missing_fields()}")
        return NewReservation(
            first_name=str(self.first_name),
            last_name=str(self.last_name),
            car_plate=str(self.car_plate),
            start=self.start,  # type: ignore[arg-type]  # guaranteed by is_complete
            end=self.end,  # type: ignore[arg-type]
            space_type=self.space_type,
        )


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """A failed rule; ``fields`` are cleared from the draft and asked for again."""

    fields: tuple[str, ...]
    message: str


class ReservationValidator:
    """Business rules for a reservation draft (only checks fields that are present)."""

    def __init__(
        self,
        repository: ParkingRepository,
        clock: Clock,
        *,
        max_days: int = 14,
        min_minutes: int = 30,
        max_active_per_thread: int | None = None,
        timezone: str = "Europe/Berlin",
    ) -> None:
        self._repo = repository
        self._clock = clock
        self._max = timedelta(days=max_days)
        self._min = timedelta(minutes=min_minutes)
        self.max_active_per_thread = max_active_per_thread
        self._timezone = timezone

    def limit_reached(self, thread_id: str | None) -> bool:
        """True if this conversation already holds the maximum of active bookings."""
        if thread_id is None or self.max_active_per_thread is None:
            return False
        active = self._repo.count_active_for_thread(thread_id, self._clock())
        return active >= self.max_active_per_thread

    def validate(self, draft: ReservationDraft) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        for name_field in ("first_name", "last_name"):
            value = getattr(draft, name_field)
            if value is not None and (len(value) > 50 or not _NAME_RE.match(value)):
                issues.append(
                    ValidationIssue((name_field,), f"The {FIELD_LABELS[name_field]} looks invalid.")
                )
        if draft.car_plate is not None and not (
            4 <= len(draft.car_plate) <= 10 and _PLATE_RE.match(draft.car_plate)
        ):
            issues.append(
                ValidationIssue(
                    ("car_plate",),
                    "The car number should contain letters and digits, e.g. AB-1234.",
                )
            )
        issues.extend(self._validate_period(draft))
        return issues

    def _validate_period(self, draft: ReservationDraft) -> list[ValidationIssue]:
        start, end, now = draft.start, draft.end, self._clock()
        issues = self._dst_issues(draft)
        if issues:
            return issues
        if start is not None:
            if start <= now:
                issues.append(ValidationIssue(("start",), "The start time must be in the future."))
            elif not self._repo.is_open_at(start):
                issues.append(ValidationIssue(("start",), self._closed_message(start, "start")))
        if end is not None:
            if start is not None and end <= start:
                issues.append(
                    ValidationIssue(("end",), "The end time must be after the start time.")
                )
            elif not self._repo.is_open_at(end):
                issues.append(ValidationIssue(("end",), self._closed_message(end, "end")))
        if issues or start is None or end is None:
            return issues

        if end - start > self._max:
            issues.append(
                ValidationIssue(("end",), f"Reservations can last at most {self._max.days} days.")
            )
            return issues
        if end - start < self._min:
            minutes = int(self._min.total_seconds() // 60)
            issues.append(
                ValidationIssue(("end",), f"Reservations must last at least {minutes} minutes.")
            )
            return issues
        free = self._repo.count_available(start, end).get(draft.space_type.value, 0)
        if free == 0:
            issues.append(
                ValidationIssue(
                    ("start", "end"),
                    f"Unfortunately no {draft.space_type.value} space is free for that period. "
                    "Please choose another time or space type.",
                )
            )
        return issues

    def _dst_issues(self, draft: ReservationDraft) -> list[ValidationIssue]:
        issues = []
        for label, moment in (("start", draft.start), ("end", draft.end)):
            problem = moment and local_time_problem(moment, self._timezone)
            if moment and problem:
                issues.append(
                    ValidationIssue(
                        (label,),
                        f"{moment:%d %b %H:%M} is {problem} because of the daylight-saving "
                        f"switch; please pick another {label} time.",
                    )
                )
        return issues

    def _closed_message(self, moment: datetime, label: str) -> str:
        hours = self._repo.get_hours_for(moment.date())
        when = moment.strftime("%A %d %b %H:%M")
        if hours is None:
            return f"The car park is closed on {moment:%A}; please pick another {label}."
        return (
            f"The {label} ({when}) is outside opening hours "
            f"({hours.open_time:%H:%M}-{hours.close_time:%H:%M}). Entry and exit are only "
            "possible while the car park is open."
        )
