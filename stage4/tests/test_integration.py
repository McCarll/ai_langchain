"""Integration: the real pipeline graph + the real stage 2 AdminService + the real stage 3
exporter and MCP server app (in process). The named scenarios are the evaluation's."""

from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from parking_pipeline.app import create_pipeline_app
from parking_pipeline.evaluation import SCENARIOS
from tests.conftest import ADMIN_KEY, CHAT_KEY, book

ADMIN = {"X-API-Key": ADMIN_KEY}


@pytest.mark.parametrize(("name", "scenario"), SCENARIOS, ids=[n for n, _ in SCENARIOS])
def test_scenario(name, scenario):
    result = scenario()
    assert result.passed, (name, result.checks, result.details)


def test_concurrent_rest_approvals_give_one_line(env):
    reply = book(env)
    rid = reply.last_reservation_id
    app = create_pipeline_app(env.runtime, env.settings, start_background=False)
    codes: list[tuple[int, bool]] = []
    with TestClient(app) as client:
        barrier = threading.Barrier(4)

        def approve() -> None:
            barrier.wait()
            response = client.post(
                f"/admin/reservations/{rid}/decision",
                json={"decision": "approve"},
                headers={"X-API-Key": ADMIN_KEY},
            )
            codes.append((response.status_code, response.json()["applied"]))

        threads = [threading.Thread(target=approve) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        env.runtime.resumer.run_once()
        env.runtime.service.tick_extensions()
        conversation = client.app.state.thread_tokens.token_for(env.customer(0).thread_id)
        notices = client.get(
            f"/chat/{conversation}/notices", headers={"X-Chat-Key": CHAT_KEY}
        ).json()["notices"]
    assert sorted(codes) == [(200, False), (200, False), (200, False), (200, True)]
    assert len(env.sink.lines()) == 1 and len(notices) == 1


def test_health_degraded_during_an_outage_then_ok(tmp_path, clock):
    from parking_pipeline.loadtest.harness import build_load_env
    from tests.conftest import decide

    env = build_load_env(tmp_path / "o", mcp="inproc", clock=clock)
    try:
        uncached = env.settings.model_copy(update={"pipeline_health_cache_s": 0})
        app = create_pipeline_app(env.runtime, uncached, start_background=False)
        with TestClient(app) as client:
            env.server.down = True
            reply = book(env)
            decide(env, reply.last_reservation_id)
            env.runtime.resumer.run_once()
            recording = env.runtime.bot.recording_of(env.customer(0).thread_id)
            assert recording["status"] == "deferred"
            trail = []
            for _ in range(3):
                clock.advance(seconds=2)
                env.runtime.service.tick_extensions()
                trail.append(client.get("/pipeline/health", headers=ADMIN).json()["status"])
            env.server.down = False
            clock.advance(seconds=2)
            env.runtime.service.tick_extensions()
            trail.append(client.get("/pipeline/health", headers=ADMIN).json()["status"])
        assert trail[-2:] == ["degraded", "ok"]
        assert len(env.sink.lines()) == 1
        assert env.runtime.bot.pipeline_status(reply.last_reservation_id).recorded_by == "worker"
    finally:
        env.close()


def test_record_node_does_not_wait_for_a_row_in_retry_back_off(tmp_path):
    # Regression: with the MCP server down, a row in retry back-off made the node
    # poll for the full PIPELINE_RECORD_WAIT_S while holding the conversation lock
    # (the resumer took ~5 s per approval). Now it is ``deferred`` at once.
    import time

    from parking_pipeline.loadtest.harness import build_load_env
    from tests.conftest import decide

    env = build_load_env(tmp_path / "b", mcp="inproc", pipeline_record_wait_s=5.0)
    try:
        rids = [book(env, i).last_reservation_id for i in range(3)]
        env.server.down = True
        for rid in rids:
            decide(env, rid)
        env.runtime.service.tick_extensions()  # worker round: every row now backs off
        started = time.perf_counter()
        assert env.runtime.resumer.run_once() == 3
        assert time.perf_counter() - started < 2.0
        states = [env.runtime.bot.recording_of(env.customer(i).thread_id) for i in range(3)]
        assert [s["status"] for s in states] == ["deferred"] * 3
        assert {s["error_code"] for s in states} == {"unreachable"}
        env.server.down = False
        env.runtime.export_store.requeue(rids[0])
        env.runtime.service.tick_extensions()  # nothing lost: the outbox writes them
    finally:
        env.close()
