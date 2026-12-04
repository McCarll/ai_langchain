import io

import pytest
from pydantic import SecretStr

from parking_admin import cli
from parking_admin.chatbot import HitlReply
from tests.conftest import make_settings
from tests.fakes import make_reservation


@pytest.fixture
def file_settings(tmp_path):
    return make_settings(tmp_path)


def _booked(settings) -> int:
    """A pending reservation in the settings' file database (as the chat process leaves it)."""
    from parking_bot.chatbot import create_repository

    repository = create_repository(settings)
    try:
        return make_reservation(repository).id  # fixed dates in 2030: not time-dependent
    finally:
        repository.close()


def test_pending_and_decide_against_a_file_database(file_settings):
    rid = _booked(file_settings)
    out, err = io.StringIO(), io.StringIO()
    assert cli.main(["pending"], file_settings, out=out, err=err) == 0
    assert f"#{rid}" in out.getvalue() and "John S." in out.getvalue()
    out = io.StringIO()
    assert cli.main(["decide", str(rid), "reject", "--reason", "full"], file_settings, out=out) == 0
    assert f"Request #{rid} is rejected." in out.getvalue()
    out = io.StringIO()
    assert cli.main(["decide", str(rid), "reject"], file_settings, out=out) == 0
    assert "already recorded" in out.getvalue()
    assert cli.main(["decide", str(rid), "approve"], file_settings, out=out, err=err) == 1
    assert "reservation is rejected" in err.getvalue()
    out = io.StringIO()
    cli.main(["pending"], file_settings, out=out)
    assert "No requests" in out.getvalue()


def test_init_db_is_idempotent(file_settings):
    out = io.StringIO()
    assert cli.main(["init-db"], file_settings, out=out) == 0
    assert cli.main(["init-db"], file_settings, out=out) == 0
    assert out.getvalue().count("Database ready") == 2
    rid = _booked(file_settings)
    pending = io.StringIO()
    cli.main(["pending"], file_settings, out=pending)
    assert f"#{rid}" in pending.getvalue()


def test_demo_offline_exit_code_and_transcript():
    out = io.StringIO()
    assert cli.main(["demo", "--offline", "--scenario", "reject"], out=out) == 0
    assert "REJECTED" in out.getvalue() and "[ADMIN CONSOLE]" in out.getvalue()


def test_serve_without_api_key_exits_2(file_settings):
    err = io.StringIO()
    settings = file_settings.model_copy(update={"admin_api_key": None})
    assert cli.main(["serve"], settings, err=err) == 2
    assert "ADMIN_API_KEY" in err.getvalue()


def test_serve_runs_uvicorn_with_the_app(file_settings, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        "uvicorn.run", lambda app, host, port: seen.update(app=app, host=host, port=port)
    )
    assert cli.main(["serve", "--port", "8123"], file_settings) == 0
    assert seen["host"] == "127.0.0.1" and seen["port"] == 8123
    assert seen["app"].title.startswith("CityPark")


def test_serve_with_telegram_polls_inbound(file_settings, monkeypatch):
    settings = file_settings.model_copy(
        update={
            "admin_notifier": "telegram",
            "telegram_bot_token": SecretStr("1:x"),
            "telegram_admin_chat_id": 5,
        }
    )
    seen = {}
    monkeypatch.setattr("uvicorn.run", lambda app, host, port: seen.update(app=app))
    assert cli.main(["serve"], settings) == 0
    assert seen["app"].state.worker.inbound is not None


def test_chat_without_key_exits_2(file_settings):
    err = io.StringIO()
    assert cli.main(["chat"], file_settings, err=err) == 2


def test_invalid_environment_exits_2(monkeypatch):
    monkeypatch.setenv("ADMIN_NOTIFIER", "telegram")
    cli.get_admin_settings.cache_clear()
    err = io.StringIO()
    try:
        assert cli.main(["pending"], err=err) == 2
    finally:
        cli.get_admin_settings.cache_clear()
    assert "TELEGRAM_BOT_TOKEN" in err.getvalue()


class _Bot:
    def __init__(self) -> None:
        self.notices = [["Good news, John!"], []]

    def collect_notices(self, thread_id):
        return self.notices.pop(0) if self.notices else []

    def ask(self, message, thread_id):
        return HitlReply(
            text="Submitted.", intent="reservation", blocked=False, latency_s=0.0,
            last_reservation_id=7, awaiting_admin=True,
        )  # fmt: skip


def test_notice_poller_and_waiting_hint():
    out = io.StringIO()
    poller = cli.NoticePoller(_Bot(), 0.01, out)  # type: ignore[arg-type]
    assert poller.poll_once() == []  # no conversation yet
    ask = cli.with_waiting_hint(_Bot().ask, poller)
    reply = ask("yes", "t9")
    assert poller.thread_id == "t9" and "[waiting for the administrator: request #7]" in reply.text
    assert poller.poll_once() == ["Good news, John!"]
    assert "[admin] Good news, John!" in out.getvalue()
    poller.start()
    poller.stop()


def test_resumed_chat_polls_its_thread_from_the_start(file_settings, monkeypatch):
    """With --thread-id, decisions made while the REPL was closed show up at once."""
    seen = {}

    def fake_repl(ask, *, thread_id, debug, read, out):
        seen["poller_thread"] = poller_holder["poller"].thread_id
        return 0

    poller_holder = {}
    real_init = cli.NoticePoller.__init__

    def capture(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        poller_holder["poller"] = self

    from tests.fakes import FakeBrain, make_llm

    monkeypatch.setattr(cli.NoticePoller, "__init__", capture)
    monkeypatch.setattr("parking_bot.cli.run_repl", fake_repl)
    monkeypatch.setattr("parking_bot.llm.create_chat_model", lambda s: make_llm(FakeBrain()))
    monkeypatch.setattr("parking_bot.vectorstore.create_knowledge_base", lambda s, e: None)
    code = cli.cmd_chat(file_settings, thread_id="resume-me", debug=False, persist=False)
    assert code == 0 and seen["poller_thread"] == "resume-me"


def test_cmd_chat_wires_repl(file_settings, monkeypatch, knowledge_base):
    from tests.fakes import FakeBrain, make_llm

    monkeypatch.setattr("parking_bot.llm.create_chat_model", lambda s: make_llm(FakeBrain()))
    monkeypatch.setattr(
        "parking_bot.vectorstore.create_knowledge_base", lambda s, e: knowledge_base
    )
    inputs = iter(["I'd like to book a space", "/quit"])
    out = io.StringIO()
    code = cli.cmd_chat(
        file_settings,
        thread_id="cli-t",
        debug=False,
        persist=True,
        read=lambda _: next(inputs),
        out=out,
    )
    assert code == 0 and "Please tell me your first name" in out.getvalue()
