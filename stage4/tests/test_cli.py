import io

import httpx
import pytest
from fastapi.testclient import TestClient
from parking_bot.llm import ConfigurationError

from parking_pipeline import cli
from parking_pipeline.app import create_pipeline_app
from tests.conftest import book, decide, make_settings


def run(argv, settings=None):
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(argv, settings, out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_init_db_and_status(tmp_path):
    settings = make_settings(tmp_path)
    code, _, err = run(["status"], settings)
    assert code == 1 and "init-db" in err
    code, out, _ = run(["init-db"], settings)
    assert code == 0 and "Export outbox ready" in out and "Pipeline checkpoints" in out
    assert run(["init-db"], settings)[0] == 0  # idempotent
    code, out, _ = run(["status"], settings)
    assert code == 0 and "No escalated reservations" in out


def test_status_shows_the_trace(env):
    reply = book(env)
    decide(env, reply.last_reservation_id)
    env.runtime.service.tick_extensions()
    code, out, _ = run(["status"], env.settings)
    assert code == 0 and "recorded" in out and "export=written/written" in out
    assert env.customer(0).first_name not in out and env.customer(0).thread_id not in out
    code, out, _ = run(["status", "--id", str(reply.last_reservation_id)], env.settings)
    assert code == 0 and out.startswith(f"#{reply.last_reservation_id}")
    code, _, err = run(["status", "--id", "999"], env.settings)
    assert code == 1 and "not found" in err


def test_check_exit_codes(env):
    code, out, _ = run(["check"], env.settings)  # MCP URL of the settings is not served
    assert code == 1 and "[ok] database reachable" in out and "[FAIL] MCP server" in out
    off = env.settings.model_copy(update={"mcp_export_mode": "off"})
    code, out, _ = run(["check"], off)
    assert code == 0 and "[ok] PIPELINE_CHAT_KEY set" in out
    weak = off.model_copy(update={"pipeline_chat_key": None})
    assert run(["check"], weak)[0] == 1


def test_graph_command(tmp_path):
    target = tmp_path / "docs" / "graph.mmd"
    code, out, _ = run(["graph", "--out", str(target)])
    assert code == 0 and "written" in out
    assert "record_reservation" in target.read_text()
    code, out, _ = run(["graph", "--xray"])
    assert code == 0 and "guard_input" in out


def test_demo_command():
    code, out, _ = run(["demo", "--offline", "--scenario", "reject"])
    assert code == 0 and "=== OK ===" in out


def test_serve_fails_fast_without_keys(tmp_path):
    settings = make_settings(tmp_path, pipeline_chat_key=None)
    code, _, err = run(["serve"], settings)
    assert code == 2 and "PIPELINE_CHAT_KEY must be set" in err
    no_mcp = make_settings(tmp_path, mcp_api_key=None)
    code, _, err = run(["serve"], no_mcp)
    assert code == 2 and "MCP_API_KEY" in err


def test_http_chat_repl(env):
    settings = env.settings.model_copy(update={"admin_notice_poll_s": 60.0})
    app = create_pipeline_app(env.runtime, settings, start_background=False)
    lines = iter([*env.customer(0).booking_turns(), "/quit"])
    out = io.StringIO()
    with TestClient(app) as client:
        code = cli.cmd_chat(
            settings,
            url="http://testserver",
            embedded=False,
            thread_id=env.customer(0).thread_id,
            debug=False,
            read=lambda prompt: next(lines),
            out=out,
            http_client=client,
        )
    assert code == 0
    assert "waiting for the administrator: request #1" in out.getvalue()


def test_http_client_error_mapping():
    token = "A" * 22 + "." + "B" * 22
    codes = {"notices": 401, "chat": 429}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(codes["notices" if "notices" in request.url.path else "chat"])

    client = cli.HttpChatClient(
        "http://x", "k" * 20, client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    assert client.collect_notices("t1") == []  # no conversation yet: no request at all
    with pytest.raises(ConfigurationError, match="chat key"):
        client.collect_notices(token)  # a token label resumes that conversation
    with pytest.raises(RuntimeError, match="too many"):
        client.ask("hi", "t1")
    codes["chat"] = 403
    with pytest.raises(ConfigurationError, match="conversation token"):
        client.ask("hi", token)
    client.client.close()


def test_http_client_gets_its_token_from_the_server(env):
    from fastapi.testclient import TestClient

    from parking_pipeline.app import create_pipeline_app

    out = io.StringIO()
    app = create_pipeline_app(env.runtime, env.settings, start_background=False)
    with TestClient(app) as http:
        client = cli.HttpChatClient(
            "http://testserver",
            env.settings.pipeline_chat_key.get_secret_value(),
            client=http,
            out=out,
        )
        client.ask("hello", "local-label")
        token = client.token_of("local-label")
        assert token is not None and app.state.thread_tokens.verify(token)
        assert token in out.getvalue()  # printed once, to resume with --thread-id
        client.ask("what are the opening hours?", "local-label")
        assert client.token_of("local-label") == token and out.getvalue().count(token) == 1
        assert client.collect_notices("local-label") == []


def test_embedded_bot_uses_the_outbox_gateway(tmp_path):
    settings = make_settings(tmp_path)
    bot, closers = cli.build_embedded_bot(settings, **cli.offline_components(settings))
    try:
        assert bot.gateway.mode == "outbox"
        assert bot.ask("hello", "e1").text
    finally:
        cli._close_all(closers)
    off = make_settings(tmp_path, mcp_export_mode="off")
    bot, closers = cli.build_embedded_bot(off, **cli.offline_components(off))
    assert bot.gateway.mode == "disabled"
    cli._close_all(closers)
    code, _, err = run(["chat", "--embedded"], settings)  # needs OPENAI_API_KEY
    assert code == 2 and "Configuration error" in err


def test_load_test_passthrough():
    code, out, _ = run(["load-test", "--profile", "smoke", "--only", "B3", "--stdout"])
    assert code == 0 and "## B3" in out and "Result: PASS" in out
