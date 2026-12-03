"""Graph nodes. Each node is a method of ``ChatbotNodes`` with injected dependencies."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from parking_bot.db import (
    NoSpaceAvailableError,
    ParkingRepository,
    ReservationLimitError,
)
from parking_bot.graph.state import ChatState, Intent
from parking_bot.guardrails import REFUSAL_MESSAGE, Guardrails
from parking_bot.pricing import estimate_price
from parking_bot.prompts import (
    ASSISTANT_NAME,
    EXTRACTION_SYSTEM,
    INFO_SYSTEM,
    INTENT_SYSTEM,
    SMALLTALK_SYSTEM,
)
from parking_bot.reservation import (
    FIELD_LABELS,
    Clock,
    ReservationDraft,
    ReservationExtraction,
    ReservationValidator,
    ValidationIssue,
    to_local_naive,
)
from parking_bot.tools import build_tools
from parking_bot.vectorstore import KnowledgeBase

logger = logging.getLogger(__name__)

_YES_WORDS = r"(yes|y|yeah|yep|sure|ok|okay|confirm\w*|correct|that'?s (right|correct)|go ahead)"
#: A *plain* confirmation: affirmative words, optional politeness, nothing else.
#: "ok, but make it 18:00" is deliberately not a confirmation.
_YES_RE = re.compile(
    rf"^\s*{_YES_WORDS}([\s,.!]+(please|thanks|thank you|{_YES_WORDS}|book it|do it))*[\s.!]*$",
    re.I,
)
_NO_RE = re.compile(r"^\s*(no|nope|n|not quite|wrong)\b", re.I)
#: Text that can carry a date/time; without it a confirmation keeps the stored period.
_TIME_TEXT_RE = re.compile(
    r"\d|\b(today|tomorrow|tonight|morning|noon|afternoon|evening|midnight|hours?|minutes?|"
    r"days?|week|weekend|mon|tue|wed|thu|fri|sat|sun)\w*\b|\b(am|pm)\b",
    re.I,
)
_BOOK_RE = re.compile(r"\b(book|reserve|reservation|booking)\b", re.I)
_GREETING_RE = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|good (morning|evening))\b", re.I)


class IntentDecision(BaseModel):
    intent: Intent = Field(description="info, reservation or smalltalk")


@dataclass(frozen=True)
class GraphDependencies:
    llm: BaseChatModel
    knowledge_base: KnowledgeBase
    repository: ParkingRepository
    guardrails: Guardrails
    clock: Clock
    timezone: str = "Europe/Berlin"
    retriever_k: int = 4
    history_window: int = 20
    max_tool_rounds: int = 3
    max_reservation_days: int = 14
    min_reservation_minutes: int = 30
    max_active_reservations_per_thread: int | None = 3
    availability_window_minutes: int = 60


# ----------------------------------------------------------------------------- helpers
def message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        part.get("text", "") if isinstance(part, dict) else str(part) for part in content
    )


def last_human_text(messages: Sequence[AnyMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message_text(message)
    return ""


def recent_history(messages: Sequence[AnyMessage], window: int) -> list[AnyMessage]:
    """Last ``window`` messages, cut so the slice starts at a user message.

    Starting at a ``HumanMessage`` guarantees we never send an orphaned
    ``ToolMessage`` without the ``AIMessage`` that requested it.
    """
    tail = list(messages[-window:])
    for index, message in enumerate(tail):
        if isinstance(message, HumanMessage):
            return tail[index:]
    return tail[-1:] if tail else []


_ABOUT_BOOKING_RE = re.compile(
    r"^\s*(how|what|when|can i (see|view|check|cancel)|show|is my|are my|do i)\b", re.I
)


def keyword_intent(text: str, *, in_progress: bool) -> Intent:
    """Deterministic fallback when the LLM router fails."""
    if in_progress and (_YES_RE.match(text) or _NO_RE.match(text)):
        return "reservation"
    if _BOOK_RE.search(text) and (in_progress or not _ABOUT_BOOKING_RE.match(text)):
        return "reservation"
    if _GREETING_RE.match(text):
        return "smalltalk"
    return "info"


def format_context(docs: Sequence[dict]) -> str:
    if not docs:
        return "(no relevant documents found)"
    return "\n\n".join(f"[{i}] {d['title']}\n{d['content']}" for i, d in enumerate(docs, 1))


def _fmt_dt(value: datetime) -> str:
    return value.strftime("%a %d %b %Y %H:%M")


# ------------------------------------------------------------------------------ nodes
class ChatbotNodes:
    def __init__(self, deps: GraphDependencies) -> None:
        self.deps = deps
        self.tools = build_tools(
            deps.repository,
            deps.clock,
            availability_window=timedelta(minutes=deps.availability_window_minutes),
            max_days=deps.max_reservation_days,
        )
        self._agent = deps.llm.bind_tools(self.tools)
        self._agent_final = deps.llm.bind_tools(self.tools, tool_choice="none")
        self._router = deps.llm.with_structured_output(IntentDecision, method="function_calling")
        self._extractor = deps.llm.with_structured_output(
            ReservationExtraction, method="function_calling"
        )
        self.validator = ReservationValidator(
            deps.repository,
            deps.clock,
            max_days=deps.max_reservation_days,
            min_minutes=deps.min_reservation_minutes,
            max_active_per_thread=deps.max_active_reservations_per_thread,
            timezone=deps.timezone,
        )

    # ---------------------------------------------------------------- guardrails
    def guard_input(self, state: ChatState) -> dict:
        messages = state["messages"]
        last = messages[-1]
        check = self.deps.guardrails.check_input(message_text(last))
        update: dict = {
            "blocked": not check.allowed,
            "retrieved_docs": [],
            "tool_rounds": 0,
            "input_events": [e.to_state() for e in check.events],
            "output_events": [],
        }
        new_messages: list[AnyMessage] = []
        if check.text != message_text(last):
            # Same id => add_messages replaces the raw message with the redacted one.
            new_messages.append(HumanMessage(content=check.text, id=last.id))
        if not check.allowed:
            new_messages.append(AIMessage(content=REFUSAL_MESSAGE))
        if new_messages:
            update["messages"] = new_messages
        return update

    def guard_output(self, state: ChatState) -> dict:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage):
            return {}
        draft = ReservationDraft.model_validate(state.get("reservation") or {})
        allowed = draft.personal_values() + list((state.get("customer") or {}).values())
        check = self.deps.guardrails.check_output(message_text(last), allowed)
        if not check.events:
            return {}
        return {
            "messages": [last.model_copy(update={"content": check.text})],
            "output_events": [e.to_state() for e in check.events],
        }

    # -------------------------------------------------------------------- routing
    def classify_intent(self, state: ChatState) -> dict:
        draft = ReservationDraft.model_validate(state.get("reservation") or {})
        awaiting = bool(state.get("awaiting_confirmation"))
        in_progress = awaiting or not draft.is_empty
        text = last_human_text(state["messages"])
        system = INTENT_SYSTEM.format(assistant=ASSISTANT_NAME, in_progress=in_progress)
        try:
            decision = self._router.invoke(
                [SystemMessage(system), *recent_history(state["messages"], 6)]
            )
            intent: Intent = decision.intent  # type: ignore[union-attr]
        except Exception:
            logger.exception("Intent router failed; using keyword fallback")
            intent = keyword_intent(text, in_progress=in_progress)
        if awaiting and intent == "smalltalk":
            intent = "reservation"  # "yes", "ok", "thanks, go ahead" while confirming
        update: dict = {"intent": intent}
        if awaiting and intent != "reservation":
            # The user left the booking flow (e.g. asked an info question): a later,
            # unrelated "ok" must not confirm the old summary. The draft is kept and
            # the summary is shown again on return.
            update["awaiting_confirmation"] = False
        return update

    # ----------------------------------------------------------------------- info
    def retrieve(self, state: ChatState) -> dict:
        query = last_human_text(state["messages"])
        chunks = self.deps.knowledge_base.search(query, k=self.deps.retriever_k)
        docs = [c.to_state() | {"content": c.content} for c in chunks]
        return {"retrieved_docs": docs}

    def info_agent(self, state: ChatState) -> dict:
        now = self.deps.clock()
        system = INFO_SYSTEM.format(
            assistant=ASSISTANT_NAME,
            now=now.strftime("%Y-%m-%d %H:%M"),
            weekday=now.strftime("%A"),
            context=format_context(state.get("retrieved_docs") or []),
        )
        rounds = state.get("tool_rounds", 0)
        model = self._agent if rounds < self.deps.max_tool_rounds else self._agent_final
        history = recent_history(state["messages"], self.deps.history_window)
        response = model.invoke([SystemMessage(system), *history])
        return {
            "messages": [response],
            "tool_rounds": rounds + (1 if getattr(response, "tool_calls", None) else 0),
        }

    def smalltalk(self, state: ChatState) -> dict:
        system = SMALLTALK_SYSTEM.format(assistant=ASSISTANT_NAME)
        response = self.deps.llm.invoke(
            [SystemMessage(system), *recent_history(state["messages"], 6)]
        )
        return {"messages": [response]}

    # ---------------------------------------------------------------- reservation
    def _extract(self, state: ChatState, draft: ReservationDraft) -> ReservationExtraction:
        now = self.deps.clock()
        awaiting = bool(state.get("awaiting_confirmation"))
        system = EXTRACTION_SYSTEM.format(
            now=now.strftime("%Y-%m-%d %H:%M"),
            weekday=now.strftime("%A"),
            timezone=self.deps.timezone,
            draft=draft.model_dump_json(exclude_none=True),
            awaiting=awaiting,
        )
        text = last_human_text(state["messages"])
        try:
            result = self._extractor.invoke(
                [SystemMessage(system), *recent_history(state["messages"], 6)]
            )
            extraction = (
                result
                if isinstance(result, ReservationExtraction)
                else ReservationExtraction.model_validate(result)
            )
        except Exception:
            logger.exception("Reservation extraction failed; using rule-based fallback")
            extraction = ReservationExtraction()
        if awaiting and extraction.confirmation is None:
            if _YES_RE.match(text):
                extraction.confirmation = True
            elif _NO_RE.match(text):
                extraction.confirmation = False
        if awaiting and extraction.confirmation and not _TIME_TEXT_RE.search(text):
            # LLMs sometimes re-emit (slightly different) dates on a plain "yes";
            # without any date/time text in the message the stored period stands.
            extraction.start = extraction.end = None
        for field in ("start", "end"):
            value = getattr(extraction, field)
            if value is not None:
                setattr(extraction, field, to_local_naive(value, self.deps.timezone))
        return extraction

    def reservation(self, state: ChatState, config: RunnableConfig) -> dict:
        draft = ReservationDraft.model_validate(state.get("reservation") or {})
        awaiting = bool(state.get("awaiting_confirmation"))
        thread_id = str((config.get("configurable") or {}).get("thread_id", "anonymous"))
        extraction = self._extract(state, draft)

        if extraction.cancel:
            return self._reply(
                "No problem, I have discarded the reservation details. "
                "Is there anything else I can help you with?",
                ReservationDraft(),
                awaiting=False,
            )

        merged = draft.merge(extraction.field_updates())
        changed = {f for f in type(draft).model_fields if getattr(merged, f) != getattr(draft, f)}
        if awaiting and not changed:
            if extraction.confirmation:
                return self._submit(draft, thread_id)
            if extraction.confirmation is False:
                return self._reply(
                    "Sure, what would you like to change? You can update the name, car "
                    "number, period or space type.",
                    draft,
                    awaiting=False,
                )

        draft = merged
        issues = self.validator.validate(draft)
        invalid = {f for issue in issues for f in issue.fields}
        draft = draft.without(invalid)
        if issues or not draft.is_complete:
            return self._reply(self._follow_up(draft, issues), draft, awaiting=False)
        if self.validator.limit_reached(thread_id):
            return self._limit_reply(draft)
        return self._reply(self._summary(draft), draft, awaiting=True)

    def _limit_reply(self, draft: ReservationDraft) -> dict:
        return self._reply(
            f"You already have {self.validator.max_active_per_thread} active reservation "
            "requests in this conversation, which is the maximum. Please wait until they are "
            "processed or contact the help line +1-555-0100.",
            draft,
            awaiting=False,
        )

    def _submit(self, draft: ReservationDraft, thread_id: str) -> dict:
        # Re-validate: time has passed since the summary was shown (start may now be in
        # the past, hours or availability may have changed).
        issues = self.validator.validate(draft)
        if issues:
            invalid = {f for issue in issues for f in issue.fields}
            draft = draft.without(invalid)
            return self._reply(self._follow_up(draft, issues), draft, awaiting=False)
        try:
            record = self.deps.repository.create_reservation(
                draft.to_new_reservation(),
                thread_id,
                max_active_per_thread=self.validator.max_active_per_thread,
                now=self.deps.clock(),
            )
        except ReservationLimitError:
            return self._limit_reply(draft)
        except NoSpaceAvailableError:
            draft = draft.without({"start", "end"})
            return self._reply(
                "I'm sorry, the last free space for that period was just taken. "
                "Please suggest another period.",
                draft,
                awaiting=False,
            )
        text = (
            f"Thank you, {record.first_name}! Your reservation request #{record.id} for space "
            f"{record.space_id} ({record.space_type}) from {_fmt_dt(record.start)} to "
            f"{_fmt_dt(record.end)} for car {record.car_plate} has been submitted. "
            "Its status is PENDING until an administrator confirms it."
        )
        update = self._reply(text, ReservationDraft(), awaiting=False)
        update["customer"] = {
            "first_name": record.first_name,
            "last_name": record.last_name,
            "car_plate": record.car_plate,
        }
        update["last_reservation_id"] = record.id
        return update

    @staticmethod
    def _reply(text: str, draft: ReservationDraft, *, awaiting: bool) -> dict:
        return {
            "messages": [AIMessage(content=text)],
            "reservation": draft.to_state(),
            "awaiting_confirmation": awaiting,
        }

    @staticmethod
    def _follow_up(draft: ReservationDraft, issues: Sequence[ValidationIssue]) -> str:
        parts = [issue.message for issue in issues if issue.message]
        missing = draft.missing_fields()
        if draft.is_empty and not issues:
            parts.append("I'd be happy to help you reserve a parking space.")
        if missing:
            labels = [FIELD_LABELS[f] for f in missing]
            listed = (
                labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]
            )
            parts.append(f"Please tell me your {listed}.")
        return " ".join(parts)

    def _summary(self, draft: ReservationDraft) -> str:
        start, end = draft.start, draft.end
        if start is None or end is None:
            raise ValueError("summary needs a complete period")
        tariff = self.deps.repository.get_tariff(draft.space_type)
        price = f"{estimate_price(tariff, start, end):.2f} {tariff.currency}" if tariff else "n/a"
        return (
            "Please confirm your reservation:\n"
            f"- Name: {draft.first_name} {draft.last_name}\n"
            f"- Car number: {draft.car_plate}\n"
            f"- Space type: {draft.space_type.value}\n"
            f"- From: {_fmt_dt(start)}\n"
            f"- To: {_fmt_dt(end)}\n"
            f"- Estimated price: {price}\n"
            'Reply "yes" to confirm, or tell me what to change.'
        )


# --------------------------------------------------------------------------- routers
def route_after_guard(state: ChatState) -> Literal["blocked", "ok"]:
    return "blocked" if state.get("blocked") else "ok"


def route_intent(state: ChatState) -> Intent:
    return state.get("intent", "info")


def route_after_agent(state: ChatState) -> Literal["tools", "done"]:
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else "done"
