"""Offline test doubles for chat models."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, ConfigDict, Field

Responder = Callable[[list[BaseMessage]], AIMessage]
StructuredResponder = Callable[[type, list[BaseMessage]], Any]


def last_human(messages: Sequence[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


class ScriptedChatModel(BaseChatModel):
    """Chat model whose replies are computed by plain Python callables.

    * ``respond(messages)`` -> ``AIMessage`` for ``invoke`` / tool-bound calls.
    * ``structured(schema, messages)`` -> instance of ``schema`` (or raises) for
      ``with_structured_output``.

    Unlike ``GenericFakeChatModel`` it supports ``bind_tools`` and
    ``with_structured_output`` and is order-independent, which keeps graph tests
    deterministic.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    respond: Responder = lambda messages: AIMessage(content="ok")
    structured: StructuredResponder | None = None
    bound_tool_choice: str | None = None
    calls: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append("invoke" if self.bound_tool_choice is None else self.bound_tool_choice)
        message = self.respond(list(messages))
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools, *, tool_choice: str | None = None, **kwargs):
        return self.model_copy(update={"bound_tool_choice": tool_choice or "auto"})

    def with_structured_output(self, schema, *, include_raw: bool = False, **kwargs):
        def _run(messages):
            if self.structured is None:
                raise RuntimeError("no structured responder configured")
            if isinstance(messages, BaseModel):  # PromptValue-like
                messages = messages.to_messages()
            return self.structured(schema, list(messages))

        return RunnableLambda(_run)
