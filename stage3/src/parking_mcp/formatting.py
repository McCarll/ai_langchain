"""The exact line format of the reservations file, built by the server only.

``Name | Car Number | Reservation Period | Approval Time``, e.g.::

    John Smith | AB-123-CD | 2030-01-08 09:00 - 2030-01-08 17:00 | 2030-01-07 10:05:12+01:00

Customer-controlled fields (name, plate) are made inert before they are written:

1. NFKC, control/bidi/zero-width characters removed, all whitespace (incl. newlines)
   collapsed to one space (``parking_admin.sanitize.clean_field``) and truncated;
2. a spreadsheet-formula prefix (``= + - @``) is neutralised with a leading ``'``;
3. ``\\`` -> ``\\\\`` and ``|`` -> ``\\|`` (decodable with ``parse_line``).

So a field can never start a second line or add a field. Times are printed exactly as
the client sent them (the admin process sends car-park local time): the period without
an offset (readability), the approval time with its UTC offset. The server does not
convert them into its own ``TIMEZONE``, so a server with another zone setting cannot
shift the printed times.
"""

from __future__ import annotations

from datetime import datetime, tzinfo
from zoneinfo import ZoneInfo

from parking_admin.sanitize import clean_field

from parking_mcp.models import ReservationEntry

SEPARATOR = " | "
HEADER = "# Name | Car Number | Reservation Period | Approval Time"
MAX_NAME_LEN = 100
MAX_PLATE_LEN = 32
FORMULA_PREFIXES = ("=", "+", "-", "@")
PERIOD_FORMAT = "%Y-%m-%d %H:%M"
FIELD_COUNT = 4


class FormatError(ValueError):
    """Structurally invalid data (empty field after cleaning, naive datetime ...)."""


def clean_text(value: object, max_len: int) -> str:
    """One inert, truncated line of text; formula prefixes neutralised."""
    text = clean_field(value, max_len=max_len)
    if text.startswith(FORMULA_PREFIXES):
        text = "'" + text
    return text


def escape_field(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|")


def _local(value: datetime, zone: tzinfo | None) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise FormatError("datetimes must be timezone-aware")
    return value if zone is None else value.astimezone(zone)


def format_period(start: datetime, end: datetime, zone: tzinfo | None = None) -> str:
    local_start, local_end = _local(start, zone), _local(end, zone)
    if local_end <= local_start:
        raise FormatError("the period must end after it starts")
    return f"{local_start:{PERIOD_FORMAT}} - {local_end:{PERIOD_FORMAT}}"


def format_approval(value: datetime, zone: tzinfo | None = None) -> str:
    """``2030-01-07 10:05:12+01:00``: the sent local time with its UTC offset."""
    return _local(value, zone).isoformat(sep=" ", timespec="seconds")


def format_line(entry: ReservationEntry, zone: tzinfo | str | None = None) -> str:
    """The line for one approval (without the trailing newline).

    ``zone=None`` (the server) prints the times as sent; a zone converts them first
    (tests and tools that want a fixed zone).
    """
    tz = ZoneInfo(zone) if isinstance(zone, str) else zone
    name = clean_text(entry.name, MAX_NAME_LEN)
    plate = clean_text(entry.car_number, MAX_PLATE_LEN)
    if not name or not plate:
        raise FormatError("name and car number must not be empty")
    fields = (
        escape_field(name),
        escape_field(plate),
        format_period(entry.period_start, entry.period_end, tz),
        format_approval(entry.approved_at, tz),
    )
    return SEPARATOR.join(fields)


def parse_line(line: str) -> tuple[str, ...]:
    """Split a file line into its (unescaped) fields; inverse of ``format_line``."""
    fields: list[str] = []
    current: list[str] = []
    chars = iter(line.rstrip("\n"))
    for char in chars:
        if char == "\\":
            current.append(next(chars, ""))
        elif char == "|":
            fields.append("".join(current))
            current = []
        else:
            current.append(char)
    fields.append("".join(current))
    # separators are " | ": drop the one space on each side of every inner border
    result = []
    for index, field in enumerate(fields):
        if index > 0:
            field = field.removeprefix(" ")  # noqa: PLW2901
        if index < len(fields) - 1:
            field = field.removesuffix(" ")  # noqa: PLW2901
        result.append(field)
    return tuple(result)
