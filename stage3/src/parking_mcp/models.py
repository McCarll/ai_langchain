"""Data exchanged between the exporter (MCP client) and the MCP server."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

Outcome = Literal["written", "duplicate"]
#: Raw input caps (generous; the server truncates the *cleaned* value further).
MAX_NAME_INPUT = 200
MAX_PLATE_INPUT = 64
#: SQLite/SQL INTEGER ids of the parking database fit easily; caps absurd input
MAX_RESERVATION_ID = 2**31 - 1


class ErrorCode(StrEnum):
    """Generic error codes: tool errors carry only the code, never customer data."""

    INVALID_INPUT = "invalid_input"
    CONFLICT = "conflict"
    INTEGRITY = "integrity"
    STORAGE = "storage"
    BUSY = "busy"
    INTERNAL = "internal"
    UNREACHABLE = "unreachable"
    UNAUTHORIZED = "unauthorized"
    TIMEOUT = "timeout"
    PROTOCOL = "protocol"
    RATE_LIMITED = "rate_limited"


#: codes a retry cannot fix (bad data / tampered file): ``failed`` at once, still retried
#: slowly so that an operator fix (``parking-mcp retry``) heals them
PERMANENT_CODES = frozenset({ErrorCode.INVALID_INPUT, ErrorCode.CONFLICT, ErrorCode.INTEGRITY})


class ReservationEntry(BaseModel):
    """One approved reservation as the file stores it (structured; the server builds the line)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reservation_id: int = Field(ge=1, le=MAX_RESERVATION_ID)
    name: str = Field(min_length=1, max_length=MAX_NAME_INPUT)
    car_number: str = Field(min_length=1, max_length=MAX_PLATE_INPUT)
    period_start: AwareDatetime
    period_end: AwareDatetime
    approved_at: AwareDatetime

    @model_validator(mode="after")
    def _period_is_positive(self) -> ReservationEntry:
        if self.period_end <= self.period_start:
            raise ValueError("period_end must be after period_start")
        return self

    def tool_arguments(self) -> dict[str, object]:
        """JSON arguments of the MCP tool call."""
        return self.model_dump(mode="json")


class WriteResult(BaseModel):
    """Result of the ``record_confirmed_reservation`` tool (structured content)."""

    ok: bool = True
    outcome: Outcome
    reservation_id: int
