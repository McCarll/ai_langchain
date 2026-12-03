"""LangGraph state schema.

Everything stored here is JSON-friendly (dicts / primitives) so the SQLite
checkpointer can persist it without custom serializers.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Intent = Literal["info", "reservation", "smalltalk"]
INTENTS: tuple[Intent, ...] = ("info", "reservation", "smalltalk")


class ChatState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    intent: Intent
    #: ReservationDraft.to_state() - partially collected booking details
    reservation: dict
    awaiting_confirmation: bool
    #: personal values of the user (allowed unmasked in answers after booking)
    customer: dict
    last_reservation_id: int | None
    #: per-turn diagnostics
    retrieved_docs: list[dict]
    blocked: bool
    tool_rounds: int
    #: guardrail audit records of the current turn (types/rule names only, no values)
    input_events: list[dict]
    output_events: list[dict]
