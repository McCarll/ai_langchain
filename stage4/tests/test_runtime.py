import pytest
from parking_bot.llm import ConfigurationError

from parking_pipeline.runtime import CheckpointOwner
from tests.conftest import book, decide, make_settings


def test_runtime_shares_one_repository_and_clock(env):
    runtime = env.runtime
    assert runtime.bot.admin_repo is runtime.service.admin_repo
    assert runtime.bot.store is runtime.service.store
    assert runtime.bot.clock is runtime.service.clock is runtime.clock
    assert runtime.exporter is not None and runtime.exporter in runtime.service.extensions
    assert runtime.export_store is runtime.exporter.store
    assert runtime.gateway.mode == "inline"


def test_health_ok_degraded_and_down(tmp_path, clock, monkeypatch):
    from parking_pipeline.loadtest.harness import build_load_env

    env = build_load_env(tmp_path / "h", mcp="inproc", clock=clock)
    try:
        runtime = env.runtime
        health = runtime.health()
        assert health.status == "ok"
        assert health.components["worker"] == "stopped"  # nobody expects it in this test
        assert set(health.to_dict()) == {"status", "components", "version"}
        env.server.down = True
        reply = book(env)
        decide(env, reply.last_reservation_id)
        for _ in range(3):  # MCP_MAX_SEND_ATTEMPTS=3 -> failed -> degraded
            assert runtime.exporter.export_one(reply.last_reservation_id).status in (
                "deferred",
                "failed",
            )
            clock.advance(seconds=2)
        assert runtime.health().status == "degraded"
        assert runtime.health().components["exports"] == "degraded"
        details = runtime.health_details(probe_mcp=True)
        assert details["mcp_reachable"] is False and details["record_mode"] == "inline"
        assert details["exports"]["failed"] == 1 and "nodes" in details
        env.server.down = False
        assert runtime.exporter.export_one(reply.last_reservation_id).status == "written"
        assert runtime.health().status == "ok"
        monkeypatch.setattr(runtime, "_database_ok", lambda: False)
        assert runtime.health().status == "down"
    finally:
        env.close()


def test_expected_threads_that_stopped_are_degraded(env):
    runtime = env.runtime
    runtime.attach_worker(None, expected=True, resumer=True)  # type: ignore[arg-type]
    components = runtime.health().components
    assert components["worker"] == "degraded" and components["resumer"] == "degraded"


def test_close_is_idempotent(tmp_path):
    from parking_pipeline.loadtest.harness import build_load_env

    env = build_load_env(tmp_path / "x", mcp="off")
    assert env.runtime.gateway.mode == "disabled" and env.runtime.exporter is None
    env.runtime.close()
    env.runtime.close()
    env.close()


def test_checkpoint_owner_allows_one_process(tmp_path):
    settings = make_settings(tmp_path)
    first = CheckpointOwner(settings).acquire()
    try:
        with pytest.raises(ConfigurationError, match="another process owns"):
            CheckpointOwner(settings).acquire()
    finally:
        first.release()
    CheckpointOwner(settings).acquire().release()  # free again


def test_cached_health_computes_at_most_once_per_window(env, monkeypatch):
    runtime = env.runtime
    calls = []
    real = runtime.health

    def counting():
        calls.append(1)
        return real()

    monkeypatch.setattr(runtime, "health", counting)
    first = runtime.cached_health(60)
    assert all(runtime.cached_health(60) is first for _ in range(50))
    assert len(calls) == 1
    runtime.cached_health(0)  # max age 0 = always fresh
    assert len(calls) == 2
