"""The pipeline graph: one LangGraph from the customer's message to the stored booking.

START -> chat (stage 1 graph: RAG + reservation intake, as a subgraph)
      -(new confirmed reservation)-> queue_for_admin -> await_admin [interrupt]
      -(approved)-> record_reservation -(recorded)-> END
                                       -(deferred/failed)-> defer_recording -> END
      -(rejected | timeout | detached)-> END
      -(no new reservation)-> END

* ``chat``, ``queue_for_admin`` and ``await_admin`` are stage 1/2 code, reused
  unchanged (``PipelineNodes`` subclasses ``HitlNodes``; ``interrupt()`` stays the
  first statement of ``await_admin``, the decision is read from the database after it).
* ``record_reservation`` calls the ``RecordingGateway`` (stage 3 outbox + MCP client);
  it is idempotent, bounded in time and never raises, so re-running it after a crash
  is harmless and an MCP outage never loses the approval: the row stays in the
  outbox and the admin worker retries it (``defer_recording`` makes that visible).
"""

from __future__ import annotations

import logging
from typing import Any, Literal, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from parking_admin.hitl_graph import HitlNodes, OutcomeText, route_after_chat
from parking_admin.store import EscalationStore
from parking_bot.db import ReservationAdminRepository, ReservationRecord
from parking_bot.graph import GraphDependencies, build_graph
from parking_bot.reservation import Clock
from parking_mcp.exporter import is_exportable

from parking_pipeline.recording import RecordingGateway, RecordingOutcome
from parking_pipeline.state import STATUS_DEFERRED, Decision, PipelineState
from parking_pipeline.timing import (
    NodeTimings,
    log_event,
    thread_hash,
    thread_of,
    timed_node,
    timed_subgraph,
)

NODE_NAMES: tuple[str, ...] = (
    "chat",
    "queue_for_admin",
    "await_admin",
    "record_reservation",
    "defer_recording",
)


def decision_of(record: ReservationRecord | None, *, outcome_told: bool) -> Decision:
    """The decision after a resume, from the database (the source of truth).

    ``outcome_told``: stage 2 added an outcome text in this resume - for a still
    pending request that only happens for a timeout.
    """
    if record is not None and record.status == "approved":
        return "approved"
    if record is not None and record.status == "rejected":
        return "rejected"
    return "timeout" if record is not None and outcome_told else "detached"


def route_after_admin(state: PipelineState) -> Literal["record", "end"]:
    return "record" if state.get("decision") == "approved" else "end"


def route_after_record(state: PipelineState) -> Literal["done", "deferred"]:
    status = (state.get("recording") or {}).get("status")
    return "deferred" if status in STATUS_DEFERRED else "done"


class PipelineNodes(HitlNodes):
    def __init__(
        self,
        deps: GraphDependencies,
        *,
        store: EscalationStore,
        admin_repo: ReservationAdminRepository,
        clock: Clock,
        outcome_text: OutcomeText,
        gateway: RecordingGateway,
        timings: NodeTimings,
    ) -> None:
        super().__init__(
            deps, store=store, admin_repo=admin_repo, clock=clock, outcome_text=outcome_text
        )
        self.gateway = gateway
        self.timings = timings

    def queue_for_admin(self, state: PipelineState, config: RunnableConfig) -> dict:
        update = super().queue_for_admin(state, config)
        log_event("escalated", rid=update["escalated_id"], thread=thread_hash(thread_of(config)))
        # a new request: forget the decision/recording of an earlier one in this thread
        return {**update, "decision": None, "recording": None}

    def await_admin(self, state: PipelineState, config: RunnableConfig) -> dict:
        update = super().await_admin(state, config)  # interrupt() is its first statement
        rid = state.get("escalated_id")
        record = self.admin_repo.get(int(rid)) if rid is not None else None  # read-only
        decision = decision_of(record, outcome_told=bool(update.get("messages")))
        log_event("decided", rid=rid, decision=decision, thread=thread_hash(thread_of(config)))
        return {**update, "decision": decision}

    def record_reservation(self, state: PipelineState, config: RunnableConfig) -> dict:
        rid = int(state.get("escalated_id") or 0)
        try:
            record = self.admin_repo.get(rid)
            if record is None or not is_exportable(record):
                outcome = RecordingOutcome("skipped", rid, self.gateway.mode, "not_approved")
            else:
                outcome = self.gateway.record(rid)
        except Exception as exc:  # never raise: the approval is committed already
            outcome = RecordingOutcome("failed", rid, self.gateway.mode, type(exc).__name__)
        self.timings.count(f"recording.{outcome.status}", rid=rid)
        log_event(
            "recorded",
            rid=rid,
            status=outcome.status,
            via=outcome.via,
            code=outcome.error_code,
            thread=thread_hash(thread_of(config)),
        )
        return {"recording": outcome.to_state(self.clock())}

    def defer_recording(self, state: PipelineState, config: RunnableConfig) -> dict:
        recording = state.get("recording") or {}
        rid = recording.get("reservation_id")
        self.timings.count("deferred", rid=rid)
        log_event(
            "deferred",
            level=logging.WARNING,
            rid=rid,
            status=recording.get("status"),
            code=recording.get("error_code"),
        )
        return {}


def build_pipeline_graph(
    deps: GraphDependencies,
    checkpointer: BaseCheckpointSaver | None,
    *,
    store: EscalationStore,
    admin_repo: ReservationAdminRepository,
    clock: Clock,
    outcome_text: OutcomeText,
    gateway: RecordingGateway,
    timings: NodeTimings,
) -> CompiledStateGraph:
    """Signature compatible with stage 2's ``graph_factory`` hook (+ gateway, timings)."""
    nodes = PipelineNodes(
        deps,
        store=store,
        admin_repo=admin_repo,
        clock=clock,
        outcome_text=outcome_text,
        gateway=gateway,
        timings=timings,
    )
    graph = StateGraph(PipelineState)
    # stage 1, unchanged, as a subgraph (it uses the parent's checkpointer)
    graph.add_node("chat", cast(Any, timed_subgraph("chat", timings, build_graph(deps, None))))
    functions = {
        "queue_for_admin": nodes.queue_for_admin,
        "await_admin": nodes.await_admin,
        "record_reservation": nodes.record_reservation,
        "defer_recording": nodes.defer_recording,
    }
    for name, function in functions.items():
        graph.add_node(name, cast(Any, timed_node(name, timings, function)))
    graph.add_edge(START, "chat")
    graph.add_conditional_edges("chat", route_after_chat, {"queue": "queue_for_admin", "done": END})
    graph.add_edge("queue_for_admin", "await_admin")
    graph.add_conditional_edges(
        "await_admin", route_after_admin, {"record": "record_reservation", "end": END}
    )
    graph.add_conditional_edges(
        "record_reservation", route_after_record, {"done": END, "deferred": "defer_recording"}
    )
    graph.add_edge("defer_recording", END)
    return graph.compile(checkpointer=checkpointer)


def export_mermaid(graph: CompiledStateGraph, *, xray: bool = False) -> str:
    """Mermaid text of the compiled graph (``xray``: expand the stage 1 subgraph)."""
    return graph.get_graph(xray=1 if xray else 0).draw_mermaid()
