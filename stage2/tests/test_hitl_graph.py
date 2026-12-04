"""Spike + contract of the parent graph: stage 1 subgraph -> interrupt() -> resume."""

from __future__ import annotations

import sqlite3

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from parking_bot.db import ReservationStatus
from parking_bot.graph import GraphDependencies

from parking_admin.hitl_graph import (
    INTERRUPT_TYPE,
    build_hitl_graph,
    outcome_kind,
    route_after_chat,
)
from parking_admin.messages import compose_user_message
from tests.fakes import BOOKING_TURNS, PLATE, make_llm


@pytest.fixture
def make_graph(brain, knowledge_base, repository, guardrails, clock, store, admin_repo):
    def make(checkpointer):
        deps = GraphDependencies(
            llm=make_llm(brain),
            knowledge_base=knowledge_base,
            repository=repository,
            guardrails=guardrails,
            clock=clock,
        )
        return build_hitl_graph(
            deps,
            checkpointer,
            store=store,
            admin_repo=admin_repo,
            clock=clock,
            outcome_text=compose_user_message,
        )

    return make


def _cfg(thread: str = "t1") -> dict:
    return {"configurable": {"thread_id": thread}}


def _book(graph, thread: str = "t1") -> dict:
    state: dict = {}
    for text in BOOKING_TURNS:
        state = graph.invoke({"messages": [HumanMessage(content=text)]}, _cfg(thread))
    return state


def test_incomplete_or_unconfirmed_booking_is_not_escalated(make_graph, store):
    graph = make_graph(InMemorySaver())
    for text in BOOKING_TURNS[:-1]:  # everything but the final "yes"
        state = graph.invoke({"messages": [HumanMessage(content=text)]}, _cfg())
        assert "__interrupt__" not in state
    assert state["awaiting_confirmation"] is True
    assert store.counts() == {"queued": 0, "sent": 0, "failed": 0}
    assert graph.get_state(_cfg()).next == ()


def test_confirmed_booking_pauses_at_await_admin(make_graph, store):
    graph = make_graph(InMemorySaver())
    state = _book(graph)
    rid = state["last_reservation_id"]
    (pending,) = state["__interrupt__"]
    assert pending.value == {"type": INTERRUPT_TYPE, "reservation_id": rid, "thread_id": "t1"}
    snapshot = graph.get_state(_cfg())
    assert snapshot.next == ("await_admin",)
    assert snapshot.values["escalated_id"] == rid and snapshot.values["awaiting_admin"]
    assert "PENDING until an administrator confirms it" in state["messages"][-1].content
    assert PLATE in state["messages"][-1].content  # own three-part plate not masked
    assert store.get(rid).status == "queued" and store.get(rid).thread_id == "t1"


@pytest.mark.parametrize("persistent", [False, True], ids=["memory", "sqlite"])
def test_resume_with_decision_appends_outcome(
    make_graph, admin_repo, store, clock, persistent, tmp_path
):
    conn = sqlite3.connect(tmp_path / "cp.db", check_same_thread=False) if persistent else None
    graph = make_graph(SqliteSaver(conn) if conn else InMemorySaver())
    try:
        rid = _book(graph)["last_reservation_id"]
        admin_repo.decide(rid, ReservationStatus.APPROVED, decided_by="t", now=clock())
        state = graph.invoke(Command(resume={"kind": "decided", "reservation_id": rid}), _cfg())
        assert "__interrupt__" not in state
        assert "APPROVED" in state["messages"][-1].content
        assert PLATE in state["messages"][-1].content
        assert state["awaiting_admin"] is False
        assert graph.get_state(_cfg()).next == ()
        assert store.counts()["queued"] == 1  # queue_for_admin did not run again on resume
        # the conversation continues normally afterwards, without a new escalation
        after = graph.invoke({"messages": [HumanMessage(content="hours?")]}, _cfg())
        assert "__interrupt__" not in after and after["messages"][-1].content
    finally:
        if conn:
            conn.close()


def test_resume_detached_and_timeout(make_graph, admin_repo):
    graph = make_graph(InMemorySaver())
    rid = _book(graph)["last_reservation_id"]
    before = len(graph.get_state(_cfg()).values["messages"])
    detached = graph.invoke(Command(resume={"kind": "detached", "reservation_id": rid}), _cfg())
    assert len(detached["messages"]) == before  # nothing said to the user
    rid2 = _book(graph, "t2")["last_reservation_id"]
    timeout = graph.invoke(Command(resume={"kind": "timeout", "reservation_id": rid2}), _cfg("t2"))
    assert "has not responded yet" in timeout["messages"][-1].content
    assert admin_repo.get(rid2).status == "pending"


def test_outcome_text_passes_output_guardrail(make_graph, admin_repo, clock):
    graph = make_graph(InMemorySaver())
    rid = _book(graph)["last_reservation_id"]
    admin_repo.decide(
        rid,
        ReservationStatus.REJECTED,
        decided_by="t",
        reason="mail boss@evil.example",
        now=clock(),
    )
    state = graph.invoke(Command(resume={"kind": "decided", "reservation_id": rid}), _cfg())
    text = state["messages"][-1].content
    assert "REJECTED" in text and "boss@evil.example" not in text and "<EMAIL_ADDRESS>" in text


def test_routing_and_outcome_helpers(admin_repo):
    assert route_after_chat({"last_reservation_id": 7, "escalated_id": None}) == "queue"
    assert route_after_chat({"last_reservation_id": 7, "escalated_id": 7}) == "done"
    assert route_after_chat({}) == "done"
    assert outcome_kind("decided", None) is None
