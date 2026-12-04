import threading

from parking_admin.models import AdminDecision
from parking_admin.notifier import AdminReply, NotifierError
from parking_admin.worker import Worker
from tests.fakes import make_reservation


class ScriptedInbound:
    def __init__(self, *batches, error: Exception | None = None) -> None:
        self.batches = list(batches)
        self.error = error
        self.polled = threading.Event()

    def poll_once(self):
        self.polled.set()
        if self.error is not None:
            raise self.error
        return self.batches.pop(0) if self.batches else []


def _button(rid: int, decision: str = "approve") -> AdminReply:
    return AdminReply(kind="button", decision=decision, reservation_id=rid, sender="telegram:1")


def test_run_once_dispatches_and_sweeps(service, repository, store, console):
    make_reservation(repository, store)
    Worker(service, interval_s=1).run_once()
    assert len(console.sent) == 1


def test_failing_step_does_not_stop_the_loop(service, monkeypatch, caplog):
    monkeypatch.setattr(service, "dispatch_queued", lambda: 1 / 0)
    calls = []
    monkeypatch.setattr(service, "sweep", lambda: calls.append("sweep"))
    Worker(service, interval_s=1).run_once()
    assert calls == ["sweep"] and "Worker step" in caplog.text


def test_inbound_buttons_and_text(service, repository, store, console, admin_repo):
    a = make_reservation(repository, store).id
    b = make_reservation(repository, store, plate="CD-5678").id
    inbound = ScriptedInbound(
        [
            _button(a),
            _button(a),  # replay
            _button(a, "reject"),  # conflicting
            _button(999),
            AdminReply(kind="text", text=f"reject {b} full", sender="telegram:1"),
        ]
    )
    worker = Worker(service, interval_s=1, inbound=inbound)
    assert worker.poll_inbound_once() == 5
    assert admin_repo.get(a).status == "approved" and admin_repo.get(a).decided_by == "telegram:1"
    assert admin_repo.get(b).status == "rejected"
    texts = "\n".join(console.texts)
    assert f"Request #{a} was already approved." in texts
    assert f"Request #{a} is already approved." in texts
    assert "Request #999 does not exist." in texts
    assert f"Request #{b} rejected." in texts
    assert Worker(service, interval_s=1).poll_inbound_once() == 0


def test_expired_button_and_handler_errors(service, repository, store, console, clock, monkeypatch):
    rid = make_reservation(repository, store).id
    clock.advance(days=30)
    worker = Worker(service, interval_s=1, inbound=ScriptedInbound([_button(rid)]))
    worker.poll_inbound_once()
    assert "cannot be approved" in console.texts[-1]

    def boom(decision: AdminDecision):
        raise RuntimeError("bug")

    monkeypatch.setattr(service, "decide", boom)
    assert (
        Worker(service, interval_s=1, inbound=ScriptedInbound([_button(rid)])).poll_inbound_once()
        == 1
    )
    assert "could not process your last message" in console.texts[-1]  # not lost silently


def test_failure_reply_survives_a_broken_channel(service, monkeypatch, caplog):
    def broken(*args, **kwargs):
        raise NotifierError("down")

    monkeypatch.setattr(service, "handle_admin_text", lambda *a, **k: 1 / 0)
    monkeypatch.setattr(service.notifier, "send_text", broken)
    text = AdminReply(kind="text", text="hello", sender="telegram:1")
    assert Worker(service, interval_s=1, inbound=ScriptedInbound([text])).poll_inbound_once() == 1
    assert "ZeroDivisionError" in caplog.text and "Could not reach" in caplog.text


def test_start_and_stop_threads(service, repository, store, console, monkeypatch):
    monkeypatch.setattr("parking_admin.worker.INBOUND_ERROR_BACKOFF_S", 0.01)
    make_reservation(repository, store)
    failing = ScriptedInbound(error=NotifierError("down"))
    worker = Worker(service, interval_s=0.01, inbound=failing)
    worker.start()
    worker.start()  # idempotent
    assert failing.polled.wait(2)
    worker.stop()
    assert worker._threads == [] and len(console.sent) == 1
    crashing = ScriptedInbound(error=RuntimeError("bug"))
    other = Worker(service, interval_s=0.01, inbound=crashing)
    other.start()
    assert crashing.polled.wait(2)
    other.stop()
