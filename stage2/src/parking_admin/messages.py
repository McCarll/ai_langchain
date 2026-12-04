"""Deterministic message templates (no LLM): admin request and customer outcome."""

from __future__ import annotations

from datetime import datetime

from parking_bot.db import ReservationRecord

from parking_admin.models import AdminMessage, AdminRequest, OutcomeKind
from parking_admin.sanitize import clean_field, display_name, html_escape_field

HELP_LINE = "+1-555-0100"
DATA_NOTE = "Customer-supplied values are quoted as data."


def format_period(start: datetime, end: datetime) -> str:
    if start.date() == end.date():
        return f"{start:%a %d %b %Y %H:%M} - {end:%H:%M}"
    return f"{start:%a %d %b %Y %H:%M} - {end:%a %d %b %Y %H:%M}"


def compose_admin_message(req: AdminRequest, *, full_name: bool = False) -> AdminMessage:
    """Approval request for the administrator; customer fields are sanitised and quoted."""
    rid = req.reservation_id
    name = display_name(req.first_name, req.last_name, full=full_name)
    plate = clean_field(req.car_plate, max_len=16)
    space = f"{clean_field(req.space_id, max_len=16)} ({clean_field(req.space_type, max_len=16)})"
    period = format_period(req.start, req.end)
    extra: list[str] = []
    if req.price_estimate:
        extra.append(f"Est. price: {clean_field(req.price_estimate, max_len=24)}")
    if req.free_spaces is not None:
        extra.append(
            f"Other free {clean_field(req.space_type, max_len=16)} spaces in that period: "
            f"{req.free_spaces}"
        )
    instructions = f'Reply "approve {rid}" or "reject {rid} <reason>" (or tap a button).'
    lines = [
        f"New parking reservation request #{rid}",
        f'Customer: "{name}"',
        f'Car: "{plate}"',
        f"Space: {space}",
        f"Period: {period}",
        *extra,
        instructions,
        DATA_NOTE,
    ]

    def esc(value: str) -> str:
        return html_escape_field(value, max_len=200)

    html_lines = [
        f"<b>New parking reservation request #{rid}</b>",
        f"Customer: <code>{esc(name)}</code>",
        f"Car: <code>{esc(plate)}</code>",
        f"Space: {esc(space)}",
        f"Period: {esc(period)}",
        *(esc(e) for e in extra),
        esc(instructions),
        f"<i>{DATA_NOTE}</i>",
    ]
    return AdminMessage(
        reservation_id=rid,
        text="\n".join(lines),
        html="\n".join(html_lines),
        buttons=[(f"Approve #{rid}", f"a:{rid}"), (f"Reject #{rid}", f"r:{rid}")],
    )


def compose_user_message(record: ReservationRecord, kind: OutcomeKind) -> str:
    """What the customer is told about the administrator's decision."""
    first = clean_field(record.first_name, max_len=32)
    what = (
        f"reservation request #{record.id} for space {record.space_id} "
        f"({record.space_type}), {format_period(record.start, record.end)}, "
        f"car {record.car_plate}"
    )
    reason = f' Reason: "{clean_field(record.reason, max_len=200)}".' if record.reason else ""
    if kind == "approved":
        return f"Good news, {first}! Your {what} has been APPROVED by the administrator.{reason}"
    if kind == "rejected":
        return (
            f"Sorry, {first}. Your {what} has been REJECTED by the administrator.{reason} "
            "You are welcome to request another period or space type."
        )
    return (
        f"The administrator has not responded yet. Your {what} stays PENDING; I will tell "
        f"you here as soon as there is a decision, or call the help line {HELP_LINE}."
    )
