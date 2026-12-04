import pytest
from langchain_core.messages import AIMessage
from parking_bot.db import ReservationNotFoundError, ReservationStateError

from parking_admin.admin_agent import AdminAgent
from parking_admin.models import AdminDecision
from parking_admin.notifier import ConsoleNotifier, NotifierError
from parking_admin.offline import ScriptedAdminBrain, ScriptedChatModel
from parking_admin.service import AUTO_REJECT_REASON, create_admin_service
from tests.conftest import API_KEY, _new_service, make_settings
from tests.fakes import make_reservation


class FlakyNotifier(ConsoleNotifier):
    def __init__(self, failures: int, out) -> None:
        super().__init__(out)
        self.failures = failures

    def send_request(self, message):
        if self.failures:
            self.failures -= 1
            raise NotifierError(f"telegram sendMessage: HTTP 503 {API_KEY}")
        return super().send_request(message)

    def mark_decided(self, external_id, text):
        raise NotifierError("cannot edit")


_service = _new_service


def test_dispatch_sends_each_request_once(service, repository, store, console):
    record = make_reservation(repository, store)
    assert service.dispatch_queued() == 1
    assert service.dispatch_queued() == 0
    (message,) = console.sent
    assert message.reservation_id == record.id and "28.00 EUR" in message.text
    assert "Other free standard spaces in that period: 22" in message.text
    assert store.get(record.id).status == "sent" and store.get(record.id).channel == "console"


def test_send_failures_degrade_health_but_are_retried_until_sent(
    service, repository, store, out, clock, caplog
):
    flaky = _service(service, notifier=FlakyNotifier(failures=7, out=out))
    record = make_reservation(repository, store)
    assert flaky.dispatch_queued() == 0
    escalation = store.get(record.id)
    assert escalation.status == "queued" and escalation.attempts == 1
    assert API_KEY not in escalation.last_error  # secrets redacted
    for _ in range(4):
        clock.advance(seconds=61)
        flaky.dispatch_queued()
    assert store.get(record.id).status == "failed"
    assert "still not delivered" in caplog.text and "ERROR" in caplog.text
    assert service.health() == {"status": "degraded", "version": "0.1.0"}
    assert service.health_details()["failed"] == 1
    for _ in range(2):  # never given up: retried at the capped back-off
        clock.advance(seconds=61)
        assert flaky.dispatch_queued() == 0
    clock.advance(seconds=61)
    assert flaky.dispatch_queued() == 1 and store.get(record.id).status == "sent"
    assert service.health()["status"] == "ok"


def test_claimed_rows_are_not_sent_twice_by_a_second_worker(service, repository, store, clock):
    record = make_reservation(repository, store)
    (claimed,) = store.claim_queued(clock())
    assert claimed.reservation_id == record.id
    assert service.dispatch_queued() == 0  # leased by the first worker
    clock.advance(seconds=121)  # the first worker died before mark_sent
    assert service.dispatch_queued() == 1  # at least once


def test_decide_approve_reject_replay_and_conflict(service, repository, store, console):
    a = make_reservation(repository, store)
    b = make_reservation(repository, store, plate="CD-5678")
    first = service.decide(AdminDecision(reservation_id=a.id, decision="approve"))
    assert first.applied and first.record.status == "approved"
    assert service.decide(AdminDecision(reservation_id=a.id, decision="approve")).applied is False
    with pytest.raises(ReservationStateError):
        service.decide(AdminDecision(reservation_id=a.id, decision="reject"))
    rejected = service.decide(AdminDecision(reservation_id=b.id, decision="reject", reason="full"))
    assert service.decide(AdminDecision(reservation_id=b.id, decision="reject")).applied is False
    assert rejected.record.reason == "full"
    assert console.texts == [
        f"Request #{a.id} approved (admin).",
        f"Request #{b.id} rejected (admin).",
    ]
    assert service.pending() == []


def test_decision_survives_a_notifier_failure(service, repository, store, out):
    flaky = _service(service, notifier=FlakyNotifier(failures=0, out=out))
    record = make_reservation(repository, store)
    assert flaky.decide(AdminDecision(reservation_id=record.id, decision="approve")).applied


def test_dispatch_skips_requests_decided_before_sending(service, repository, store, console):
    record = make_reservation(repository, store)
    service.decide(AdminDecision(reservation_id=record.id, decision="reject"))
    assert service.dispatch_queued() == 0 and console.sent == []
    assert store.get(record.id).channel == "skipped"


def test_resend_rules(service, repository, store):
    record = make_reservation(repository)  # never queued (e.g. created by stage 1 alone)
    service.resend(record.id)
    assert store.get(record.id).status == "queued"
    with pytest.raises(ReservationNotFoundError):
        service.resend(999)
    service.decide(AdminDecision(reservation_id=record.id, decision="approve"))
    with pytest.raises(ReservationStateError):
        service.resend(record.id)


def test_sweep_reminds_times_out_and_is_idempotent(service, repository, store, console, clock):
    record = make_reservation(repository, store)
    service.dispatch_queued()
    clock.advance(seconds=301)
    report = service.sweep()
    assert report.reminded == [record.id] and report.timed_out == []
    assert "Reminder: request" in console.texts[-1]
    clock.advance(seconds=600)
    report = service.sweep()
    assert report.reminded == [] and report.timed_out == [record.id]
    assert service.sweep().timed_out == []
    assert store.get(record.id).timed_out_at is not None
    assert repository.list_reservations_for_thread("t1")[0].status == "pending"


def test_sweep_auto_rejects_when_enabled(service, repository, store, clock, tmp_path, admin_repo):
    settings = make_settings(
        tmp_path,
        admin_decision_timeout_s=60,
        admin_reminder_after_s=30,
        admin_auto_reject_after_s=120,
    )
    auto = _service(service, settings=settings)
    record = make_reservation(repository, store)
    decided = make_reservation(repository, store, plate="CD-5678")
    auto.decide(AdminDecision(reservation_id=decided.id, decision="approve"))
    raced = make_reservation(repository, store, plate="EF-9012")
    clock.advance(seconds=121)
    real_decide = auto.decide

    def human_wins(decision):  # a human approves #raced between listing and auto-reject
        if decision.reservation_id == raced.id:
            real_decide(AdminDecision(reservation_id=raced.id, decision="approve"))
        return real_decide(decision)

    auto.decide = human_wins  # type: ignore[method-assign]
    report = auto.sweep()
    assert report.auto_rejected == [record.id]  # the race did not abort the sweep
    assert admin_repo.get(raced.id).status == "approved"
    stored = admin_repo.get(record.id)
    assert stored.status == "rejected" and stored.reason == AUTO_REJECT_REASON
    assert stored.decided_by == "system:timeout"


def test_commands_end_to_end(service, repository, store, admin_repo):
    assert "No requests" in service.handle_admin_text("list", sender="c").reply
    record = make_reservation(repository, store)
    listing = service.handle_admin_text("list", sender="c").reply
    assert f"#{record.id} John S., car AB-123-CD" in listing
    assert "approve <id>" in service.handle_admin_text("help", sender="c").reply
    missing = service.handle_admin_text("approve 999", sender="c")
    assert missing.applied is False and "reservation 999 not found" in missing.reply
    done = service.handle_admin_text(
        f"reject {record.id}, we are full", sender="console", source="console"
    )
    assert done.applied is True and done.reply == f"Request #{record.id} rejected."
    stored = admin_repo.get(record.id)
    assert stored.status == "rejected" and stored.reason == "we are full"
    replay = service.handle_admin_text(f"reject {record.id}", sender="c")
    assert replay.applied is False and "was already rejected" in replay.reply
    conflict = service.handle_admin_text(f"approve {record.id}", sender="c")
    assert conflict.applied is False and "is rejected" in conflict.reply


@pytest.mark.parametrize("text", ["ok", "yes", "no", "approve", "reject, we are full"])
def test_without_llm_bare_or_id_less_replies_never_decide(service, repository, store, text):
    record = make_reservation(repository, store)  # exactly one request pending
    answer = service.handle_admin_text(text, sender="c")
    assert answer.applied is None and answer.intent.action == "unclear"
    assert f'"approve {record.id}"' in answer.reply  # tells the exact command
    assert repository.list_reservations_for_thread("t1")[0].status == "pending"
    assert "did not understand" in service.handle_admin_text("hello", sender="c").reply


def _agent_service(service, model=None):
    return _service(service, agent=AdminAgent(model or ScriptedAdminBrain().model()))


def test_agent_proposal_needs_an_explicit_confirm(service, repository, store, admin_repo):
    first = make_reservation(repository, store)
    second = make_reservation(repository, store, plate="CD-5678")
    smart = _agent_service(service)
    answer = smart.handle_admin_text("reject the second one, car park full", sender="tg:1")
    assert answer.intent.action == "agent" and answer.applied is None
    assert answer.tool_calls == ["list_pending_requests", "propose_decision"]
    (proposal,) = answer.proposals
    assert (proposal.reservation_id, proposal.decision, proposal.reason) == (
        second.id,
        "reject",
        "car park full",
    )
    assert "NOT recorded yet: REJECT request" in answer.reply
    assert f'Reply "confirm {second.id}"' in answer.reply and "CD-5678" in answer.reply
    assert admin_repo.get(second.id).status == "pending"  # nothing happened yet
    assert smart.handle_admin_text(f"confirm {first.id}", sender="tg:1").applied is False
    confirmed = smart.handle_admin_text(f"confirm {second.id}", sender="tg:2")
    assert confirmed.applied is True and confirmed.reply == f"Request #{second.id} rejected."
    stored = admin_repo.get(second.id)
    assert stored.reason == "car park full" and stored.decided_by == "tg:2"
    again = smart.handle_admin_text(f"confirm {second.id}", sender="tg:2")
    assert again.applied is False and "no prepared decision" in again.reply  # used up


def test_agent_with_several_pending_asks_instead_of_guessing(service, repository, store):
    make_reservation(repository, store)
    make_reservation(repository, store, plate="CD-5678")
    answer = _agent_service(service).handle_admin_text("ok", sender="c")
    assert answer.proposals == [] and "Which request do you mean?" in answer.reply


def test_proposals_expire_and_explicit_commands_supersede(service, repository, store, clock):
    record = make_reservation(repository, store)
    smart = _agent_service(service)
    assert smart.handle_admin_text("approve it", sender="c").proposals
    clock.advance(seconds=601)
    assert smart.handle_admin_text(f"confirm {record.id}", sender="c").applied is False
    assert smart.handle_admin_text("approve it", sender="c").proposals
    assert smart.handle_admin_text(f"reject {record.id} full", sender="c").applied is True
    assert smart.handle_admin_text(f"confirm {record.id}", sender="c").applied is False


def test_agent_cannot_propose_modified_or_decided_requests(service, repository, store):
    record = make_reservation(repository, store)
    smart = _agent_service(service)
    modified = smart.handle_admin_text("approve it but only until 18:00", sender="c")
    assert modified.proposals == [] and "not supported" in modified.reply
    service.decide(AdminDecision(reservation_id=record.id, decision="approve"))
    model = ScriptedChatModel(
        respond=lambda messages: (
            AIMessage(content=str(messages[-1].content))
            if messages[-1].type == "tool"
            else AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "propose_decision",
                        "args": {"reservation_id": record.id, "decision": "reject"},
                        "id": "p1",
                    }
                ],
            )
        )
    )
    decided = _agent_service(service, model).handle_admin_text("reject that one", sender="c")
    assert decided.proposals == [] and "is approved" in decided.reply


def test_agent_failure_is_reported_not_guessed(service, repository, store, admin_repo):
    record = make_reservation(repository, store)

    def boom(messages):
        raise RuntimeError("LLM down")

    answer = _agent_service(service, ScriptedChatModel(respond=boom)).handle_admin_text(
        "approve it", sender="c"
    )
    assert "could not process" in answer.reply and answer.proposals == []
    assert admin_repo.get(record.id).status == "pending"


def test_health_and_factory(tmp_path, service):
    assert service.health() == {"status": "ok", "version": "0.1.0"}
    assert service.health_details() == {
        "status": "ok",
        "version": "0.1.0",
        "pending": 0,
        "queued": 0,
        "sent": 0,
        "failed": 0,
        "notifier": "console",
    }
    settings = make_settings(tmp_path, admin_llm_enabled=True, openai_api_key="sk-test")
    seen = []
    built, closers = create_admin_service(
        settings, llm_factory=lambda s: seen.append(s) or ScriptedChatModel()
    )
    try:
        assert seen == [settings] and built.health_details()["pending"] == 0
        assert built.agent.has_llm and built.agent.max_rounds == settings.admin_agent_max_rounds
    finally:
        for close in reversed(closers):
            close()
