from datetime import datetime

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from parking_bot.graph.nodes import IntentDecision
from parking_bot.reservation import ReservationExtraction

from parking_admin.offline import ScriptedAdminBrain, ScriptedBrain, ScriptedChatModel, last_human

START = datetime(2030, 1, 8, 9, 0)


def test_brain_scripts_the_booking_turns():
    brain = ScriptedBrain(START)
    book, name, details, yes = brain.turns
    assert brain.structured(IntentDecision, [HumanMessage(book)]).intent == "reservation"
    assert brain.structured(IntentDecision, [HumanMessage("hours?")]).intent == "info"
    extraction = brain.structured(ReservationExtraction, [HumanMessage(details)])
    assert extraction.car_plate == "AB-123-CD" and extraction.start == START
    assert brain.structured(ReservationExtraction, [HumanMessage(yes)]).confirmation is True
    with pytest.raises(RuntimeError, match="no scripted answer"):
        brain.structured(dict, [HumanMessage(name)])


def test_model_supports_tools_structured_output_and_plain_calls():
    brain = ScriptedBrain(START)
    model = brain.model()
    assert "open daily" in model.invoke([HumanMessage("hi")]).content
    tool_reply = model.bind_tools([]).invoke([ToolMessage(content="42 free", tool_call_id="c")])
    assert tool_reply.content == "Live data: 42 free"
    structured = model.with_structured_output(IntentDecision)
    assert structured.invoke([HumanMessage(brain.turns[0])]).intent == "reservation"
    assert model.seen and last_human([]) == ""
    with pytest.raises(RuntimeError, match="no structured responder"):
        ScriptedChatModel().with_structured_output(IntentDecision).invoke([HumanMessage("x")])


def _tool_result(name: str, payload) -> ToolMessage:
    import json

    return ToolMessage(content=json.dumps(payload), tool_call_id="c", name=name)


PENDING = [
    {"id": 7, "name": "John S.", "car_plate": "AB-1", "space_id": "B1", "start": "s", "end": "e"},
    {"id": 8, "name": "Eve K.", "car_plate": "CD-2", "space_id": "B2", "start": "s", "end": "e"},
]


def test_admin_brain_lists_first_then_proposes_the_referenced_request():
    brain = ScriptedAdminBrain()
    ask = HumanMessage("reject the second one, we are full")
    first = brain.respond([ask])
    assert first.tool_calls[0]["name"] == "list_pending_requests"
    proposal = brain.respond([ask, first, _tool_result("list_pending_requests", PENDING)])
    assert proposal.tool_calls[0]["args"] == {
        "reservation_id": 8,
        "decision": "reject",
        "reason": "we are full",
    }
    done = brain.respond([ask, _tool_result("propose_decision", {"ok": True})])
    assert "not recorded" in done.content
    refused = brain.respond([ask, _tool_result("propose_decision", {"ok": False, "error": "x"})])
    assert "could not prepare it: x" in refused.content


def test_admin_brain_summarises_or_asks_when_ambiguous():
    brain = ScriptedAdminBrain()
    listing = brain.respond(
        [HumanMessage("what is waiting?"), _tool_result("list_pending_requests", PENDING)]
    )
    assert listing.content.startswith("2 request(s) waiting") and "#8 Eve K." in listing.content
    ok = brain.respond([HumanMessage("ok"), _tool_result("list_pending_requests", PENDING)])
    assert ok.content == "Which request do you mean? Pending: #7, #8."
    by_id = brain.respond(
        [HumanMessage("approve request 8"), _tool_result("list_pending_requests", PENDING)]
    )
    assert by_id.tool_calls[0]["args"] == {"reservation_id": 8, "decision": "approve"}
    empty = brain.respond([HumanMessage("ok"), _tool_result("list_pending_requests", [])])
    assert "No requests" in empty.content
    other = brain.respond([HumanMessage("x"), _tool_result("get_reservation_request", {})])
    assert "I can list" in other.content


def test_tool_choice_none_strips_tool_calls():
    model = ScriptedAdminBrain().model().bind_tools([], tool_choice="none")
    reply = model.invoke([HumanMessage("what is pending?")])
    assert reply.tool_calls == [] and reply.content == "I have to stop here."
