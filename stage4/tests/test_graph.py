from dataclasses import replace

import pytest
from parking_bot.db import ReservationRecord

from parking_pipeline.graph import (
    NODE_NAMES,
    decision_of,
    export_mermaid,
    route_after_admin,
    route_after_record,
)
from parking_pipeline.recording import RecordingOutcome
from tests.conftest import book, decide


def test_route_tables():
    assert route_after_admin({"decision": "approved"}) == "record"
    for other in ("rejected", "timeout", "detached", None):
        assert route_after_admin({"decision": other}) == "end"
    assert route_after_admin({}) == "end"
    for status, route in [
        ("written", "done"),
        ("duplicate", "done"),
        ("skipped", "done"),
        ("disabled", "done"),
        ("deferred", "deferred"),
        ("failed", "deferred"),
    ]:
        assert route_after_record({"recording": {"status": status}}) == route
    assert route_after_record({}) == "done"


def _record(status: str) -> ReservationRecord:
    from datetime import datetime

    start = datetime(2030, 1, 8, 9)
    return ReservationRecord(
        7, "John", "Smith", "AB-1", "B1-01", "standard", start, start, status, "t1"
    )


@pytest.mark.parametrize(
    ("status", "told", "expected"),
    [("approved", False, "approved"), ("rejected", True, "rejected"),
     ("pending", True, "timeout"), ("pending", False, "detached"),
     ("cancelled", False, "detached")],
)  # fmt: skip
def test_decision_mapping(status, told, expected):
    assert decision_of(_record(status), outcome_told=told) == expected
    assert decision_of(None, outcome_told=True) == "detached"


def test_topology_and_mermaid(env):
    graph = env.runtime.bot.graph
    drawn = graph.get_graph()
    assert set(NODE_NAMES) <= set(drawn.nodes)
    edges = {(e.source, e.target) for e in drawn.edges}
    assert {
        ("__start__", "chat"),
        ("chat", "queue_for_admin"),
        ("chat", "__end__"),
        ("queue_for_admin", "await_admin"),
        ("await_admin", "record_reservation"),
        ("await_admin", "__end__"),
        ("record_reservation", "defer_recording"),
        ("record_reservation", "__end__"),
        ("defer_recording", "__end__"),
    } <= edges
    mermaid = export_mermaid(graph)
    assert all(name in mermaid for name in NODE_NAMES)
    assert "guard_input" in export_mermaid(graph, xray=True)  # the stage 1 subgraph


def test_approved_run_passes_every_node(env):
    nodes = []
    env.runtime.timings.add_listener(lambda e, f: nodes.append(f.get("node")) if e == "node" else 0)
    reply = book(env)
    decide(env, reply.last_reservation_id)
    env.runtime.resumer.run_once()
    assert [n for n in dict.fromkeys(nodes) if n] == [
        "chat", "queue_for_admin", "await_admin", "record_reservation"
    ]  # fmt: skip
    state = env.runtime.bot.graph.get_state(
        {"configurable": {"thread_id": env.customer(0).thread_id}}
    ).values
    assert state["decision"] == "approved" and state["recording"]["status"] == "written"


class Raising:
    mode = "inline"

    def record(self, rid):
        raise RuntimeError("bug")

    def close(self):
        pass


def test_record_node_skips_non_approved_and_never_raises(env):
    from parking_pipeline.graph import PipelineNodes

    nodes = PipelineNodes(
        None,  # type: ignore[arg-type]  # deps are only used by stage 2's nodes
        store=env.runtime.service.store,
        admin_repo=env.runtime.service.admin_repo,
        clock=env.runtime.clock,
        outcome_text=lambda record, kind: "",
        gateway=Raising(),
        timings=env.runtime.timings,
    )
    pending = env.reserve(0)
    skipped = nodes.record_reservation({"escalated_id": pending.id}, {})["recording"]
    assert (skipped["status"], skipped["error_code"]) == ("skipped", "not_approved")
    assert nodes.record_reservation({"escalated_id": 999}, {})["recording"]["status"] == "skipped"
    decide(env, pending.id)
    failed = nodes.record_reservation({"escalated_id": pending.id}, {})["recording"]
    assert (failed["status"], failed["error_code"]) == ("failed", "RuntimeError")
    assert nodes.defer_recording({"recording": failed}, {}) == {}
    assert env.runtime.timings.counters()["deferred"] == 1


def test_new_request_resets_decision_and_recording(env):
    reply = book(env)
    decide(env, reply.last_reservation_id)
    env.runtime.resumer.run_once()
    customer = env.customer(0)
    second = replace(
        customer, start=customer.start.replace(hour=12), end=customer.end.replace(hour=14)
    )
    for text in second.booking_turns():
        reply = env.runtime.bot.ask(text, customer.thread_id)
    values = env.runtime.bot.graph.get_state(
        {"configurable": {"thread_id": customer.thread_id}}
    ).values
    assert reply.awaiting_admin and values["decision"] is None and values["recording"] is None
    assert RecordingOutcome("written", 1, "inline").wrote is False
