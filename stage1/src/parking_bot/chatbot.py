"""Application service + composition root.

``ParkingChatbot.ask`` is the single entry point used by the CLI, the evaluation
script and (in stage 2) the HTTP API. ``build_chatbot`` wires real dependencies
from ``Settings``; tests pass fakes for the LLM / embeddings / checkpointer.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from parking_bot.config import Settings
from parking_bot.db import ParkingRepository, create_db_engine, create_session_factory, init_db
from parking_bot.db.session import SQLITE_BUSY_TIMEOUT_S
from parking_bot.graph import GraphDependencies, build_graph
from parking_bot.graph.nodes import message_text
from parking_bot.guardrails import GuardrailEvent, Guardrails, create_guardrails
from parking_bot.llm import create_chat_model, create_embeddings
from parking_bot.reservation import Clock, make_clock
from parking_bot.vectorstore import KnowledgeBase, create_knowledge_base

#: ``(deps, checkpointer) -> compiled graph``; ``build_graph`` by default.
GraphBuilder = Callable[[GraphDependencies, BaseCheckpointSaver], CompiledStateGraph]


@dataclass(frozen=True, slots=True)
class BotReply:
    text: str
    intent: str | None
    blocked: bool
    latency_s: float
    retrieved_docs: list[dict] = field(default_factory=list)
    guardrail_events: list[dict] = field(default_factory=list)
    reservation: dict = field(default_factory=dict)
    awaiting_confirmation: bool = False
    last_reservation_id: int | None = None
    #: tools the info agent called in this turn: [{"name": ..., "args": {...}}]
    tool_calls: list[dict] = field(default_factory=list)


def _current_turn(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Messages after the last user message (i.e. produced in this turn)."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index + 1 :]
    return messages


class ParkingChatbot:
    def __init__(
        self,
        graph: CompiledStateGraph,
        guardrails: Guardrails,
        *,
        closers: Sequence[Callable[[], None]] = (),
    ) -> None:
        self.graph = graph
        self.guardrails = guardrails
        self._closers = list(closers)

    def close(self) -> None:
        """Release resources that ``build_chatbot`` created itself (idempotent)."""
        while self._closers:
            self._closers.pop()()

    def ask(
        self, message: str, thread_id: str, *, callbacks: list[BaseCallbackHandler] | None = None
    ) -> BotReply:
        # Redact before invoking so card numbers etc. never reach the checkpointer.
        redaction = self.guardrails.redact_input(message)
        pre_events = (
            [GuardrailEvent("input", "redacted", ",".join(redaction.entity_types)).to_state()]
            if redaction.masked
            else []
        )
        text = redaction.text
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        if callbacks:
            config["callbacks"] = callbacks
        started = time.perf_counter()
        state = self.graph.invoke({"messages": [HumanMessage(content=text)]}, config)
        latency = time.perf_counter() - started

        answer = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
        return BotReply(
            text=message_text(answer) if answer else "",
            intent=None if state.get("blocked") else state.get("intent"),
            blocked=bool(state.get("blocked")),
            latency_s=latency,
            retrieved_docs=[
                {k: v for k, v in d.items() if k != "content"}
                for d in state.get("retrieved_docs") or []
            ],
            guardrail_events=pre_events
            + list(state.get("input_events") or [])
            + list(state.get("output_events") or []),
            reservation=dict(state.get("reservation") or {}),
            awaiting_confirmation=bool(state.get("awaiting_confirmation")),
            last_reservation_id=state.get("last_reservation_id"),
            tool_calls=[
                {"name": call["name"], "args": dict(call.get("args") or {})}
                for message in _current_turn(state["messages"])
                if isinstance(message, AIMessage)
                for call in message.tool_calls
            ],
        )


def create_repository(settings: Settings, *, seed: bool = True) -> ParkingRepository:
    settings.ensure_local_dirs()
    engine = create_db_engine(settings.database_url)
    demo_today = (
        make_clock(settings.timezone)().date() if seed and settings.seed_demo_reservations else None
    )
    init_db(engine, settings.seed_sql_path if seed else None, demo_today=demo_today)
    return ParkingRepository(create_session_factory(engine))


def create_checkpointer(settings: Settings, *, persistent: bool = True) -> BaseCheckpointSaver:
    """SQLite checkpointer (conversation survives restarts) or in-memory fallback."""
    if not persistent:
        return InMemorySaver()
    from langgraph.checkpoint.sqlite import SqliteSaver

    Path(settings.checkpoint_db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        settings.checkpoint_db_path, check_same_thread=False, timeout=SQLITE_BUSY_TIMEOUT_S
    )
    return SqliteSaver(conn)


def close_checkpointer(checkpointer: BaseCheckpointSaver) -> None:
    """Close the SQLite connection of a checkpointer from ``create_checkpointer``."""
    conn = getattr(checkpointer, "conn", None)
    if isinstance(conn, sqlite3.Connection):
        conn.close()


def build_chatbot(
    settings: Settings,
    *,
    llm: BaseChatModel | None = None,
    embeddings: Embeddings | None = None,
    knowledge_base: KnowledgeBase | None = None,
    repository: ParkingRepository | None = None,
    guardrails: Guardrails | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    clock: Clock | None = None,
    graph_builder: GraphBuilder = build_graph,
) -> ParkingChatbot:
    """Wire the chatbot. ``graph_builder`` lets stage 2 wrap the graph (HITL escalation)."""
    llm = llm or create_chat_model(settings)
    if knowledge_base is None:
        knowledge_base = create_knowledge_base(settings, embeddings or create_embeddings(settings))
    closers: list[Callable[[], None]] = []
    if repository is None:
        repository = create_repository(settings)
        closers.append(repository.close)
    guardrails = guardrails or create_guardrails(settings, llm)
    deps = GraphDependencies(
        llm=llm,
        knowledge_base=knowledge_base,
        repository=repository,
        guardrails=guardrails,
        clock=clock or make_clock(settings.timezone),
        timezone=settings.timezone,
        retriever_k=settings.retriever_k,
        history_window=settings.history_window,
        max_tool_rounds=settings.max_tool_rounds,
        max_reservation_days=settings.max_reservation_days,
        min_reservation_minutes=settings.min_reservation_minutes,
        max_active_reservations_per_thread=settings.max_active_reservations_per_thread,
        availability_window_minutes=settings.availability_window_minutes,
    )
    graph = graph_builder(deps, checkpointer if checkpointer is not None else InMemorySaver())
    return ParkingChatbot(graph, guardrails, closers=closers)
