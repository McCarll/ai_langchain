import threading
import time

from parking_pipeline.resumer import Resumer


class FakeBot:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[set] = []
        self.fail = fail

    def resume_open(self, skip=None):
        self.calls.append(set(skip or ()))
        if self.fail:
            raise RuntimeError("db down")
        return [("t1", 1)]


def test_run_once_remembers_settled_threads():
    bot = FakeBot()
    resumer = Resumer(bot, interval_s=1)
    assert resumer.run_once() == 1
    resumer.run_once()
    assert bot.calls == [set(), {("t1", 1)}]
    assert resumer.health()["runs"] == 2 and resumer.health()["settled"] == 1


def test_a_failing_round_is_logged_and_does_not_stop(caplog):
    resumer = Resumer(FakeBot(fail=True), interval_s=1)
    assert resumer.run_once() == 0
    assert resumer.last_error == "RuntimeError" and "db down" not in caplog.text


def test_start_stop_leaves_no_thread():
    bot = FakeBot()
    resumer = Resumer(bot, interval_s=0.01)
    resumer.start()
    resumer.start()  # idempotent
    deadline = time.monotonic() + 5
    while len(bot.calls) < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert resumer.running
    resumer.stop()
    assert not resumer.running
    assert not [t for t in threading.enumerate() if t.name == "pipeline-resumer"]


def test_real_bot_resumes_and_settles(env):
    from tests.conftest import book, decide

    reply = book(env)
    decide(env, reply.last_reservation_id)
    assert env.runtime.resumer.run_once() == 1
    assert env.runtime.resumer.run_once() == 0  # skipped: settled


def test_failing_threads_come_from_the_bot():
    bot = FakeBot()
    resumer = Resumer(bot, interval_s=1)
    assert resumer.failing_threads == 0  # a bot without the attribute
    bot.resume_failures = {("t1", 1): 3}
    assert resumer.failing_threads == 1 and resumer.health()["failing_threads"] == 1
