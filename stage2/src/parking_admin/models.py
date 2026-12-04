"""Pydantic DTOs shared by the API, the admin agent and the notifiers."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, TypedDict

from pydantic import BaseModel, Field

Decision = Literal["approve", "reject"]
DecisionSource = Literal["rest", "telegram", "console", "agent", "cli", "system"]
OutcomeKind = Literal["approved", "rejected", "timeout"]
#: approve/reject/confirm/list/help come from explicit commands (deterministic fast
#: path); "agent" = free text handled by the LLM tool-calling agent; "unclear" = neither.
AdminAction = Literal["approve", "reject", "confirm", "list", "help", "agent", "unclear"]


class AdminRequest(BaseModel):
    """Everything the administrator needs to decide on one reservation."""

    reservation_id: int
    first_name: str
    last_name: str
    car_plate: str
    space_id: str
    space_type: str
    start: datetime
    end: datetime
    price_estimate: str | None = None
    free_spaces: int | None = None
    created_at: datetime | None = None


class AdminMessage(BaseModel):
    reservation_id: int
    text: str
    html: str
    #: (label, callback data) - "a:7" approves #7, "r:7" rejects it
    buttons: list[tuple[str, str]] = Field(default_factory=list)


class AdminDecision(BaseModel):
    reservation_id: int
    decision: Decision
    reason: str | None = Field(default=None, max_length=200)
    decided_by: str = Field(default="admin", min_length=1, max_length=64)
    source: DecisionSource = "rest"


class DecisionBody(BaseModel):
    """Request body of ``POST /admin/reservations/{id}/decision``."""

    decision: Decision
    reason: str | None = Field(default=None, max_length=200)
    #: self-reported label (one shared API key cannot identify a person); it is stored
    #: as ``rest:<label>`` so the audit trail shows it came from the REST channel
    decided_by: str | None = Field(default=None, min_length=1, max_length=48)


class ReplyBody(BaseModel):
    """Free-text admin reply for ``POST /admin/reply``."""

    text: str = Field(min_length=1, max_length=500)


class AdminIntent(BaseModel):
    """How an administrator's message was understood."""

    action: AdminAction
    reservation_id: int | None = None
    reason: str | None = Field(default=None, max_length=200)
    #: clarification for the administrator (set by our code, never by the LLM)
    note: str | None = None


class DecisionProposal(BaseModel):
    """A decision the LLM agent prepared; nothing is recorded until a human confirms it."""

    reservation_id: int
    decision: Decision
    reason: str | None = Field(default=None, max_length=200)
    proposed_by: str
    proposed_at: datetime


class ReservationView(BaseModel):
    """What admin channels see of a reservation (last name reduced to an initial)."""

    id: int
    name: str
    car_plate: str
    space_id: str
    space_type: str
    start: datetime
    end: datetime
    status: str
    created_at: datetime | None
    age_s: int | None
    decided_at: datetime | None = None
    decided_by: str | None = None
    reason: str | None = None
    notified: bool = False


class DecisionResponse(BaseModel):
    applied: bool
    reservation: ReservationView


class ReplyResponse(BaseModel):
    reply: str
    intent: AdminIntent
    #: True/False when a decision was recorded / refused; None when none was attempted
    applied: bool | None = None
    #: decisions prepared by the agent that wait for "confirm <id>"
    proposals: list[DecisionProposal] = Field(default_factory=list)
    #: tools the LLM agent called, in order (empty on the deterministic path)
    tool_calls: list[str] = Field(default_factory=list)


class ResumeSignal(TypedDict):
    """Value passed to ``Command(resume=...)``; JSON only (checkpoint-safe)."""

    kind: Literal["decided", "timeout", "detached"]
    reservation_id: int
