from parking_pipeline.chatbot import PipelineChatbot
from tests.conftest import book, decide


def test_approval_is_recorded_by_the_graph(env):
    reply = book(env)
    assert reply.awaiting_admin and isinstance(env.runtime.bot, PipelineChatbot)
    rid = reply.last_reservation_id
    decide(env, rid)
    assert env.runtime.resumer.run_once() == 1
    thread = env.customer(0).thread_id
    recording = env.runtime.bot.recording_of(thread)
    assert recording["status"] == "written" and recording["wrote"] is True
    trace = env.runtime.bot.pipeline_status(rid)
    assert trace.stage == "recorded" and trace.recorded_by == "graph"
    (notice,) = env.runtime.bot.collect_notices(thread)
    assert "APPROVED" in notice and env.runtime.bot.collect_notices(thread) == []
    assert len(env.sink.lines()) == 1


def test_rejection_records_nothing(env):
    reply = book(env)
    decide(env, reply.last_reservation_id, "reject")
    env.runtime.resumer.run_once()
    thread = env.customer(0).thread_id
    assert env.runtime.bot.recording_of(thread) is None
    assert env.runtime.export_store.get(reply.last_reservation_id) is None
    assert env.sink.lines() == []
    assert env.runtime.bot.pipeline_status(reply.last_reservation_id).recorded_by is None


def test_status_text_variants(env):
    reply = book(env)
    rid = reply.last_reservation_id
    bot = env.runtime.bot
    assert "still waiting" in bot._status_text(rid)
    decide(env, rid)
    assert "being saved" in bot._status_text(rid)
    env.runtime.service.tick_extensions()  # the worker writes it
    assert "approved and saved" in bot._status_text(rid)
    assert "cannot find" in bot._status_text(999)
    assert bot.pipeline_status(999) is None


def test_resume_open_isolates_a_failing_thread(env, monkeypatch, caplog):
    first, second = book(env, 0), book(env, 1)
    decide(env, first.last_reservation_id)
    decide(env, second.last_reservation_id)
    bot = env.runtime.bot
    original = bot._sync_locked
    broken = env.customer(0).thread_id

    def sync(thread_id):
        if thread_id == broken:
            raise RuntimeError("customer data must not be logged")
        return original(thread_id)

    monkeypatch.setattr(bot, "_sync_locked", sync)
    settled = bot.resume_open()
    assert settled == [(env.customer(1).thread_id, second.last_reservation_id)]
    assert "customer data" not in caplog.text and "RuntimeError" in caplog.text
    assert bot.resume_open(skip=set(settled)) == []  # the broken one is still open
    key = (broken, first.last_reservation_id)
    assert bot.resume_failures == {key: 2}
    resumer = env.runtime.resumer
    assert resumer.failing_threads == 1 and resumer.health()["failing_threads"] == 1
    assert env.runtime.health().components["resumer"] == "degraded"
    assert caplog.text.count("RuntimeError") == 1  # ERROR once, not every round
    monkeypatch.setattr(bot, "_sync_locked", original)  # healed (e.g. file restored)
    assert bot.resume_open(skip=set(settled)) == [key]
    assert bot.resume_failures == {} and resumer.failing_threads == 0
    assert env.runtime.health().components["resumer"] != "degraded"


def test_open_threads_lists_decided_unnotified_only(env):
    reply = book(env)
    bot = env.runtime.bot
    assert bot.open_threads() == []  # pending: left to the customer's own poll
    decide(env, reply.last_reservation_id)
    assert bot.open_threads() == [(env.customer(0).thread_id, reply.last_reservation_id)]
    bot.collect_notices(env.customer(0).thread_id)
    assert bot.open_threads() == []
