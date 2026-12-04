import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool

from parking_admin.admin_agent import (
    ADMIN_AGENT_SYSTEM,
    MAX_ANSWER,
    AdminAgent,
    looks_like_decision,
    parse_command,
)
from parking_admin.offline import ScriptedChatModel
from tests.fakes import make_reservation


def _call(name: str, args: dict, call_id: str = "c1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def _scripted(*answers: AIMessage) -> tuple[ScriptedChatModel, list[list]]:
    """A model that returns ``answers`` in order and records every prompt it saw."""
    queue, prompts = list(answers), []

    def respond(messages):
        prompts.append(list(messages))
        return queue.pop(0)

    return ScriptedChatModel(respond=respond), prompts


def _tools(log: list):
    def list_pending_requests() -> list[dict]:
        """List pending requests."""
        log.append("list")
        return [{"id": 7, "name": "John S."}, {"id": 8, "name": "Eve K."}]

    def propose_decision(reservation_id: int, decision: str, reason: str | None = None) -> dict:
        """Prepare a decision."""
        log.append(("propose", reservation_id, decision, reason))
        return {"ok": True, "recorded": False}

    return [
        StructuredTool.from_function(list_pending_requests),
        StructuredTool.from_function(propose_decision),
    ]


@pytest.mark.parametrize(
    ("text", "action", "rid", "reason"),
    [
        ("approve 7", "approve", 7, None),
        ("/approve #7", "approve", 7, None),
        ("Accept 7!", "approve", 7, None),
        ("confirm 7", "confirm", 7, None),
        ("reject 7 car park full", "reject", 7, "car park full"),
        ("reject #7, we are full.", "reject", 7, "we are full"),
        ("reject 7", "reject", 7, None),
        ("list", "list", None, None),
        ("pending?", "list", None, None),
        ("help", "help", None, None),
    ],
)
def test_explicit_commands_need_no_llm(text, action, rid, reason):
    intent = parse_command(text)
    assert intent is not None
    assert (intent.action, intent.reservation_id, intent.reason) == (action, rid, reason)


@pytest.mark.parametrize(
    "text",
    ["ok", "yes", "Yes!", "no", "y", "approve", "reject, we are full", "ok 12345678",
     "approve 12:30", "approve the second one", "what is pending?", "no 7"],
)  # fmt: skip
def test_bare_acks_and_free_text_are_not_commands(text):
    assert parse_command(text) is None


def test_decision_words_are_detected_for_the_help_text():
    assert looks_like_decision("ok") and looks_like_decision("please reject it")
    assert not looks_like_decision("what is waiting?")


def test_agent_loop_calls_tools_the_llm_chooses():
    model, prompts = _scripted(
        _call("list_pending_requests", {}),
        _call("propose_decision", {"reservation_id": 8, "decision": "reject", "reason": "full"}),
        AIMessage(content="Prepared rejecting #8.\n\nReply 'confirm 8'."),
    )
    log: list = []
    agent = AdminAgent(model)
    run = agent.run("reject the second one, we are full", _tools(log))
    assert log == ["list", ("propose", 8, "reject", "full")]
    assert run.tool_calls == ["list_pending_requests", "propose_decision"]
    assert run.answer == "Prepared rejecting #8.\nReply 'confirm 8'."
    assert run.llm_calls == 3 and agent.llm_calls == 3 and not run.failed
    system, human = prompts[0]
    assert isinstance(system, SystemMessage) and system.content == ADMIN_AGENT_SYSTEM
    assert isinstance(human, HumanMessage) and human.content.startswith("reject the second")
    tool_result = prompts[1][-1]  # the model sees the tool output in the next round
    assert isinstance(tool_result, ToolMessage) and tool_result.name == "list_pending_requests"
    assert json.loads(tool_result.content)[1]["id"] == 8
    assert model.calls == ["auto", "auto", "auto"]  # tools were bound for every round


def test_agent_loop_is_bounded_and_forces_a_final_answer():
    endless = [_call("list_pending_requests", {}, f"c{i}") for i in range(10)]
    model, _ = _scripted(*endless)
    log: list = []
    agent = AdminAgent(model, max_rounds=2)
    run = agent.run("what is pending?", _tools(log))
    assert log == ["list", "list"] and run.llm_calls == 3  # 2 rounds + forced answer
    assert model.calls[-1] == "none" and run.answer == "I have to stop here."
    with pytest.raises(ValueError, match="max_rounds"):
        AdminAgent(model, max_rounds=0)


def test_bad_tool_calls_are_reported_back_to_the_model():
    many = AIMessage(
        content="",
        tool_calls=[{"name": "list_pending_requests", "args": {}, "id": f"m{i}"} for i in range(6)],
    )
    model, prompts = _scripted(
        _call("drop_database", {}),
        _call("propose_decision", {"reservation_id": "not-a-number", "decision": "approve"}),
        many,
        AIMessage(content=[{"type": "text", "text": "Sorry."}]),
    )
    run = AdminAgent(model, max_rounds=4).run("x", _tools([]))
    results = [m for m in prompts[-1] if isinstance(m, ToolMessage)]
    assert '"unknown tool drop_database"' in results[0].content
    assert "invalid call" in results[1].content
    assert '"too many calls"' in prompts[-1][-1].content
    assert run.answer == "Sorry." and not run.failed


def test_llm_failure_never_becomes_a_decision():
    def boom(messages):
        raise RuntimeError("LLM down")

    run = AdminAgent(ScriptedChatModel(respond=boom)).run("approve the first", _tools([]))
    assert run.failed and run.answer == "" and run.tool_calls == []
    with pytest.raises(RuntimeError, match="no LLM"):
        AdminAgent(None).run("x", [])
    assert not AdminAgent(None).has_llm


def test_long_answers_are_capped():
    model, _ = _scripted(AIMessage(content="x" * 290 + "\n" + "y" * 5000))
    answer = AdminAgent(model).run("hi", []).answer
    assert len(answer) <= MAX_ANSWER and answer.startswith("x" * 290 + "\n")


def test_outbound_messages_are_templates(repository):
    agent = AdminAgent(None)
    record = make_reservation(repository, plate="EV-1L-99")
    message = agent.compose_request(record, free_spaces=3, price="28.00 EUR")
    assert "EV-1L-99" in message.text and '"John S."' in message.text
    assert message.buttons == [(f"Approve #{record.id}", f"a:{record.id}"),
                               (f"Reject #{record.id}", f"r:{record.id}")]  # fmt: skip
    assert "APPROVED" in agent.compose_user_message(record, "approved")
