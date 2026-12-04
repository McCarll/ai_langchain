"""Deterministic, offline chat model for the demo and the evaluation (no API key).

``ScriptedChatModel`` answers through plain Python callables and supports
``bind_tools`` (including ``tool_choice="none"``) and ``with_structured_output``
(``GenericFakeChatModel`` supports neither).

* ``ScriptedBrain`` maps the scripted customer turns of the demo to stage 1's intent
  and extraction schemas.
* ``ScriptedAdminBrain`` plays the LLM of the admin agent: it emits real tool calls
  (``list_pending_requests`` -> ``propose_decision``) for the demo phrases and reads
  the tool results, so the offline demo/eval exercise the actual tool-calling loop.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from parking_bot.graph.nodes import IntentDecision
from parking_bot.reservation import ReservationExtraction
from pydantic import ConfigDict, Field

Responder = Callable[[list[BaseMessage]], AIMessage]
StructuredResponder = Callable[[type, list[BaseMessage]], Any]


def last_human(messages: Sequence[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


class ScriptedChatModel(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    respond: Responder = lambda messages: AIMessage(content="ok")
    structured: StructuredResponder | None = None
    bound_tool_choice: str | None = None
    calls: list[str] = Field(default_factory=list)
    #: message lists seen by ``with_structured_output`` (tests assert on prompts)
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append("invoke" if self.bound_tool_choice is None else self.bound_tool_choice)
        message = self.respond(list(messages))
        if self.bound_tool_choice == "none" and message.tool_calls:
            # like a real model with tool_choice="none": text only
            message = AIMessage(content=str(message.content) or "I have to stop here.")
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools: Any, *, tool_choice: str | None = None, **kwargs: Any) -> Any:
        return self.model_copy(update={"bound_tool_choice": tool_choice or "auto"})

    def with_structured_output(
        self, schema: Any, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable:
        def _run(messages: Any) -> Any:
            if self.structured is None:
                raise RuntimeError("no structured responder configured")
            if hasattr(messages, "to_messages"):
                messages = messages.to_messages()
            self.seen.append(list(messages))
            return self.structured(schema, list(messages))

        return RunnableLambda(_run)


class ScriptedBrain:
    """Script for the demo booking: book -> name -> car + period -> yes."""

    def __init__(self, start: datetime, hours: int = 8, plate: str = "AB-123-CD") -> None:
        self.turns = (
            "I'd like to book a parking space",
            "John Smith",
            f"car {plate}, {start:%A %d %B} from {start:%H:%M} for {hours} hours",
            "yes",
        )
        self.extractions = {
            self.turns[1]: ReservationExtraction(first_name="John", last_name="Smith"),
            self.turns[2]: ReservationExtraction(
                car_plate=plate, start=start, end=start + timedelta(hours=hours)
            ),
            self.turns[3]: ReservationExtraction(confirmation=True),
        }

    def structured(self, schema: type, messages: list[BaseMessage]) -> Any:
        text = last_human(messages)
        if schema is IntentDecision:
            intent = "reservation" if text in self.turns else "info"
            return IntentDecision(intent=intent)  # type: ignore[arg-type]
        if schema is ReservationExtraction:
            return self.extractions.get(text, ReservationExtraction())
        raise RuntimeError(f"no scripted answer for {getattr(schema, '__name__', schema)}")

    def respond(self, messages: list[BaseMessage]) -> AIMessage:
        if messages and isinstance(messages[-1], ToolMessage):
            return AIMessage(content=f"Live data: {messages[-1].content}")
        return AIMessage(content="CityPark Central is open daily; see the opening hours.")

    def model(self) -> ScriptedChatModel:
        return ScriptedChatModel(respond=self.respond, structured=self.structured)


_ORDINALS = {
    "first": 0, "1st": 0, "oldest": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2,
    "last": -1, "latest": -1, "newest": -1,
}  # fmt: skip
_APPROVE_WORDS = re.compile(r"\b(approve|accept|let (?:it|them|him|her) in|ok|okay|yes)\b", re.I)
_REJECT_WORDS = re.compile(r"\b(reject|decline|refuse|deny|no)\b", re.I)
_REASON_RE = re.compile(r"(?:,|\bbecause\b| - )\s*(?P<reason>.+)$", re.S)


def _tool_call(name: str, args: dict[str, Any], index: int) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}_{index}"}]
    )


class ScriptedAdminBrain:
    """Deterministic stand-in for the admin agent's LLM (tool calls, no network)."""

    def _target(self, text: str, pending: list[dict]) -> dict | None:
        if match := re.search(r"(?:#|\brequest |\bnumber )(\d{1,9})\b", text, re.I):
            return next((p for p in pending if p["id"] == int(match.group(1))), None)
        for word, index in _ORDINALS.items():
            if re.search(rf"\b{word}\b", text, re.I) and -len(pending) <= index < len(pending):
                return pending[index]
        return pending[0] if len(pending) == 1 else None

    def _after_list(
        self, text: str, decision: str | None, pending: list[dict], index: int
    ) -> AIMessage:
        if not pending:
            return AIMessage(content="No requests are waiting for a decision.")
        if decision is None:
            lines = [
                f"#{p['id']} {p['name']}, car {p['car_plate']}, space {p['space_id']}, "
                f"{p['start']} - {p['end']}"
                for p in pending
            ]
            return AIMessage(content=f"{len(pending)} request(s) waiting:\n" + "\n".join(lines))
        target = self._target(text, pending)
        if target is None:
            ids = ", ".join(f"#{p['id']}" for p in pending)
            return AIMessage(content=f"Which request do you mean? Pending: {ids}.")
        args: dict[str, Any] = {"reservation_id": target["id"], "decision": decision}
        if decision == "reject" and (reason := _REASON_RE.search(text)):
            args["reason"] = reason.group("reason").strip()
        return _tool_call("propose_decision", args, index)

    def respond(self, messages: list[BaseMessage]) -> AIMessage:
        text = last_human(messages)
        decision = (
            "reject"
            if _REJECT_WORDS.search(text)
            else "approve"
            if _APPROVE_WORDS.search(text)
            else None
        )
        last = messages[-1] if messages else None
        if not isinstance(last, ToolMessage):
            return _tool_call("list_pending_requests", {}, len(messages))
        result = json.loads(str(last.content))
        if last.name == "list_pending_requests":
            return self._after_list(text, decision, result, len(messages))
        if last.name == "propose_decision":
            if result.get("ok"):
                return AIMessage(content="I prepared that decision; it is not recorded yet.")
            return AIMessage(content=f"I could not prepare it: {result.get('error')}.")
        return AIMessage(content="I can list pending requests and prepare decisions.")

    def model(self) -> ScriptedChatModel:
        return ScriptedChatModel(respond=self.respond)
