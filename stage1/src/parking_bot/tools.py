"""LangChain tools exposing *dynamic* SQL data to the info agent.

Privacy: availability is reported as counts per space type, and there is no tool to
look up reservations by plate or name. ``get_my_reservations`` only lists bookings of
the *current* conversation; the thread id comes from the run config, never from an
LLM argument, so the model cannot ask for somebody else's bookings.

Determinism: "now"/"right now" questions call ``check_availability`` without
arguments; the window (now .. now + default window) is computed here, not by the
LLM, and every result states the exact window it covers.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool

from parking_bot.db import ParkingRepository, SpaceType
from parking_bot.pricing import estimate_price
from parking_bot.reservation import Clock

SPACE_TYPE_HELP = "one of: standard, ev, disabled"
_FMT = "%a %Y-%m-%d %H:%M"


def _parse_dt(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid datetime {value!r}; use ISO format YYYY-MM-DDTHH:MM") from exc
    return parsed.replace(tzinfo=None, second=0, microsecond=0)


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError as exc:
        raise ValueError(f"Invalid date {value!r}; use ISO format YYYY-MM-DD") from exc


def _parse_space_type(value: str | None) -> SpaceType | None:
    if value is None or not value.strip():
        return None
    try:
        return SpaceType(value.strip().lower())
    except ValueError as exc:
        raise ValueError(f"Unknown space type {value!r}; expected {SPACE_TYPE_HELP}") from exc


def _blank(value: str | None) -> bool:
    return value is None or not value.strip()


def resolve_window(
    repository: ParkingRepository,
    current: datetime,
    window: timedelta,
    *,
    start: str | None,
    end: str | None,
    day: str | None,
) -> tuple[datetime, datetime, str]:
    """Availability window as (start, end, how it was chosen); raises ``ValueError``.

    No start/end => ``current .. current + window``; only ``day`` => that day's opening
    hours; a window that has already begun is counted from ``current``.
    """
    if _blank(start) and _blank(end) and not _blank(day):
        wanted = _parse_date(str(day))
        hours = repository.get_hours_for(wanted)
        if hours is None:
            raise ValueError(f"the car park is closed on {wanted:%A %Y-%m-%d}")
        start_dt = datetime.combine(wanted, hours.open_time)
        end_dt = datetime.combine(wanted, hours.close_time)
        how = "opening hours of that day"
    else:
        start_dt = current if _blank(start) else _parse_dt(str(start))
        end_dt = start_dt + window if _blank(end) else _parse_dt(str(end))
        how = "starting now" if _blank(start) else "requested period"
    if end_dt <= start_dt:
        raise ValueError("end must be after start")
    if end_dt <= current:
        raise ValueError("the period is in the past")
    if start_dt < current:
        start_dt, how = current, f"{how}, already started: counted from now"
    return start_dt, end_dt, how


def build_tools(
    repository: ParkingRepository,
    clock: Clock,
    *,
    availability_window: timedelta = timedelta(hours=1),
    max_days: int = 14,
) -> list[BaseTool]:
    """Create tools bound to a repository (closures keep them stateless for the LLM)."""

    def now() -> datetime:
        return clock().replace(second=0, microsecond=0)

    @tool
    def get_prices() -> str:
        """Get the current parking prices (hourly rate and daily maximum) per space type."""
        tariffs = repository.get_tariffs()
        if not tariffs:
            return "No price information is available."
        lines = [
            f"- {t.space_type}: {t.hourly:.2f} {t.currency} per started hour, "
            f"max {t.daily:.2f} {t.currency} per 24 h"
            for t in tariffs
        ]
        return "Current prices:\n" + "\n".join(lines)

    @tool
    def get_working_hours() -> str:
        """Get the opening hours of the car park for every day of the week."""
        hours = repository.get_working_hours()
        if not hours:
            return "No opening hours are configured."
        lines = [f"- {h.day_name}: {h.open_time:%H:%M}-{h.close_time:%H:%M}" for h in hours]
        current = now()
        state = "open" if repository.is_open_at(current) else "closed"
        return (
            "Opening hours (entry and exit only while open):\n"
            + "\n".join(lines)
            + f"\nRight now ({current:{_FMT}}) the car park is {state}."
        )

    @tool
    def check_availability(
        start: str | None = None,
        end: str | None = None,
        space_type: str | None = None,
        date: str | None = None,
    ) -> str:
        """Count free parking spaces per type for a time window.

        Leave start and end empty for "now" / "right now" / "currently": the window then
        starts now and lasts one hour (computed by the system). For a whole day without
        times pass only ``date``: the window is that day's opening hours.

        Args:
            start: optional window start, ISO local datetime, e.g. 2026-12-05T09:00
            end: optional window end, ISO local datetime, e.g. 2026-12-05T17:00
            space_type: optional filter, one of: standard, ev, disabled
            date: optional day (YYYY-MM-DD) to check during its opening hours
        """
        try:
            start_dt, end_dt, how = resolve_window(
                repository, now(), availability_window, start=start, end=end, day=date
            )
            wanted = _parse_space_type(space_type)
        except ValueError as exc:
            return f"Error: {exc}."
        counts = repository.count_available(start_dt, end_dt)
        if wanted is not None:
            counts = {wanted.value: counts.get(wanted.value, 0)}
        summary = ", ".join(f"{stype}: {count} free" for stype, count in counts.items())
        open_now = "open" if repository.is_open_at(start_dt) else "closed"
        return (
            f"Window checked: {start_dt:{_FMT}} to {end_dt:{_FMT}} ({how}). "
            f"Car park is {open_now} at the window start. {summary}."
        )

    @tool
    def estimate_parking_price(start: str, end: str, space_type: str = "standard") -> str:
        """Estimate the parking price for a period and space type.

        Args:
            start: period start, ISO local datetime, e.g. 2026-12-05T09:00
            end: period end, ISO local datetime, e.g. 2026-12-05T17:00
            space_type: one of: standard, ev, disabled
        """
        try:
            start_dt, end_dt = _parse_dt(start), _parse_dt(end)
            stype = _parse_space_type(space_type) or SpaceType.STANDARD
        except ValueError as exc:
            return f"Error: {exc}"
        if end_dt - start_dt > timedelta(days=max_days):
            return f"Error: reservations can last at most {max_days} days."
        tariff = repository.get_tariff(stype)
        if tariff is None:
            return f"Error: no tariff for {stype.value}."
        try:
            total = estimate_price(tariff, start_dt, end_dt)
        except ValueError as exc:
            return f"Error: {exc}"
        notes = []
        if start_dt < now():
            notes.append("the start is in the past, so this period cannot be booked")
        for label, moment in (("start", start_dt), ("end", end_dt)):
            if not repository.is_open_at(moment):
                notes.append(f"the {label} is outside opening hours (no entry/exit then)")
        note = f" Note: {'; '.join(notes)}." if notes else ""
        return (
            f"Estimated price for a {stype.value} space from {start_dt:{_FMT}} to "
            f"{end_dt:{_FMT}}: {total:.2f} {tariff.currency}.{note}"
        )

    @tool
    def get_my_reservations(config: RunnableConfig) -> str:
        """List the reservations made in THIS conversation (the user's own bookings)."""
        thread_id = (config.get("configurable") or {}).get("thread_id")
        rows = repository.list_reservations_for_thread(thread_id) if thread_id else []
        if not rows:
            return "No reservations were made in this conversation."
        lines = [
            f"- #{r.id}: {r.space_type} space {r.space_id}, {r.start:{_FMT}} to "
            f"{r.end:{_FMT}}, car {r.car_plate}, status {r.status.upper()}"
            for r in rows
        ]
        return "Reservations in this conversation:\n" + "\n".join(lines)

    return [
        get_prices,
        get_working_hours,
        check_availability,
        estimate_parking_price,
        get_my_reservations,
    ]
