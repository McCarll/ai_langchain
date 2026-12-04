"""Full flow across both agents: chatbot -> outbox -> notifier -> admin -> user."""

from pydantic import SecretStr

from parking_admin.notifier.telegram import TelegramNotifier
from parking_admin.worker import Worker
from tests.conftest import _new_service
from tests.fakes import (
    ADMIN_CHAT,
    PLATE,
    START,
    TELEGRAM_TOKEN,
    FakeTelegram,
    book,
    callback_update,
)


def test_rest_approval_reaches_the_user(hitl_bot, service, console, client, admin_repo):
    reply = book(hitl_bot)
    rid = reply.last_reservation_id
    assert reply.awaiting_admin
    assert service.dispatch_queued() == 1
    assert console.sent[0].reservation_id == rid and PLATE in console.sent[0].text
    response = client.post(f"/admin/reservations/{rid}/decision", json={"decision": "approve"})
    assert response.status_code == 200 and response.json()["applied"]
    (notice,) = hitl_bot.collect_notices("t1")
    assert "APPROVED" in notice and f"#{rid}" in notice
    assert admin_repo.get(rid).status == "approved" and admin_repo.get(rid).user_notified_at
    assert not hitl_bot.is_waiting("t1")
    assert client.get(f"/admin/reservations/{rid}").json()["notified"] is True


def test_rest_rejection_frees_the_space(hitl_bot, service, client, repository):
    end = START.replace(hour=17)
    before = repository.count_available(START, end)["standard"]
    rid = book(hitl_bot).last_reservation_id
    assert repository.count_available(START, end)["standard"] == before - 1
    service.dispatch_queued()
    body = {"decision": "reject", "reason": "private event"}
    client.post(f"/admin/reservations/{rid}/decision", json=body)
    (notice,) = hitl_bot.collect_notices("t1")
    assert "REJECTED" in notice and 'Reason: "private event"' in notice
    assert repository.count_available(START, end)["standard"] == before


def test_telegram_button_through_worker(hitl_bot, service, admin_repo):
    fake = FakeTelegram()
    http = fake.client()
    telegram = TelegramNotifier(SecretStr(TELEGRAM_TOKEN), ADMIN_CHAT, client=http)
    tg_service = _new_service(service, notifier=telegram)
    worker = Worker(tg_service, interval_s=1, inbound=telegram)
    try:
        rid = book(hitl_bot).last_reservation_id
        worker.run_once()
        (request,) = fake.sent("sendMessage")
        assert f"request #{rid}" in request["text"]
        fake.updates.append([callback_update(1, f"a:{rid}")])
        assert worker.poll_inbound_once() == 1
        assert admin_repo.get(rid).decided_by == f"telegram:{ADMIN_CHAT}"
        assert fake.sent("editMessageReplyMarkup")  # buttons removed after the decision
        (notice,) = hitl_bot.collect_notices("t1")
        assert "APPROVED" in notice
        assert all(TELEGRAM_TOKEN not in str(p) for _, p in fake.requests)
    finally:
        http.close()


def test_free_text_through_the_agent_then_confirm(hitl_bot, service, client):
    rid = book(hitl_bot).last_reservation_id
    service.dispatch_queued()
    from parking_admin.admin_agent import AdminAgent
    from parking_admin.offline import ScriptedAdminBrain

    smart = _new_service(service, agent=AdminAgent(ScriptedAdminBrain().model()))
    proposal = smart.handle_admin_text("reject it, we are full", sender="rest", source="rest")
    assert proposal.proposals[0].reservation_id == rid
    assert hitl_bot.collect_notices("t1") == []  # nothing decided yet
    assert smart.handle_admin_text(f"confirm {rid}", sender="rest").applied
    (notice,) = hitl_bot.collect_notices("t1")
    assert 'Reason: "we are full"' in notice
