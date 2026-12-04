import io

import pytest
from parking_admin import cli as admin_cli
from pydantic import SecretStr

from parking_mcp import cli
from tests.conftest import make_settings
from tests.helpers import FIXED_NOW, reserve


@pytest.fixture
def file_settings(tmp_path):
    return make_settings(tmp_path, mcp_export_mode="file")


def _booked(settings) -> int:
    from parking_bot.chatbot import create_repository

    repository = create_repository(settings)
    try:
        return reserve(repository).id
    finally:
        repository.close()


def run(argv, settings=None):
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(argv, settings, out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_parser_lists_every_command():
    help_text = cli.build_parser().format_help()
    for command in ("serve-mcp", "serve-admin", "init-db", "exports", "flush", "check", "demo"):
        assert command in help_text
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["backfill", "--since", "yesterday"])


def test_serve_mcp_refuses_weak_key_and_open_bind(tmp_path):
    weak = make_settings(tmp_path, mcp_api_key=SecretStr("weak"))
    code, _, err = run(["serve-mcp"], weak)
    assert code == 2 and "too weak" in err
    code, _, err = run(["serve-mcp", "--host", "0.0.0.0"], make_settings(tmp_path))
    assert code == 2 and "MCP_ALLOWED_HOSTS" in err


def test_serve_commands_start_uvicorn(tmp_path, monkeypatch):
    import uvicorn

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append(kw))
    settings = make_settings(tmp_path)
    assert run(["serve-mcp", "--port", "9999"], settings)[0] == 0
    assert calls[-1]["port"] == 9999 and calls[-1]["access_log"] is False
    assert run(["serve-admin", "--port", "8001"], settings)[0] == 0
    assert calls[-1]["port"] == 8001
    weak_admin = make_settings(tmp_path, admin_api_key=SecretStr("x"))
    assert run(["serve-admin"], weak_admin)[0] == 2


def test_stage2_decision_then_flush_writes_the_line(file_settings):
    rid = _booked(file_settings)
    assert run(["init-db"], file_settings)[0] == 0
    # decided through the stage 2 CLI (no exporter there): the reconciler heals it
    assert admin_cli.main(["decide", str(rid), "approve"], file_settings, out=io.StringIO()) == 0
    code, out, _ = run(["flush"], file_settings)
    assert code == 0 and "written=1" in out
    lines = file_settings.output_path.read_text().splitlines()
    assert len(lines) == 1 and lines[0].startswith("John Smith | AB-123-CD | 2030-01-08 09:00")
    code, out, _ = run(["exports"], file_settings)
    assert f"#{rid}" in out and "writer=file" in out and "John" not in out
    assert run(["retry", str(rid)], file_settings)[0] == 1  # already written
    code, out, _ = run(["backfill", "--since", "2020-01-01"], file_settings)
    assert code == 0 and "0 approved" in out


def test_exports_empty_and_off_mode(tmp_path, file_settings):
    assert "empty" in run(["exports"], file_settings)[1]
    code, _, err = run(["flush"], make_settings(tmp_path, mcp_export_mode="off"))
    assert code == 2 and "disabled" in err


def test_retry_failed_row(file_settings):
    from parking_admin.chatbot import engine_of
    from parking_bot.chatbot import create_repository

    from parking_mcp.outbox import ExportStore

    rid = _booked(file_settings)
    repository = create_repository(file_settings)
    try:
        ExportStore.ensure_schema(engine_of(repository))
        store = ExportStore(repository.session_factory)
        store.enqueue(rid, FIXED_NOW)
        store.mark_failed(rid, "unreachable", FIXED_NOW, max_attempts=1)
    finally:
        repository.close()
    code, out, _ = run(["retry", str(rid)], file_settings)
    assert code == 0 and "queued again" in out


def test_check_reports_file_and_unreachable_server(tmp_path, file_settings):
    code, out, _ = run(["check"], file_settings)
    assert code == 0 and "[ok] output file writable" in out
    unreachable = make_settings(tmp_path, mcp_server_url="http://127.0.0.1:1/mcp")
    code, out, _ = run(["check"], unreachable)
    assert code == 1 and "[FAIL] MCP server" in out
    weak = make_settings(tmp_path, mcp_api_key=SecretStr("weak"))
    code, out, _ = run(["check"], weak)
    assert code == 1 and "server settings:" in out and "client settings:" in out


def test_demo_offline_exit_codes(tmp_path):
    code, out, _ = run(["demo", "--offline", "--scenario", "reject", "--output-dir", str(tmp_path)])
    assert code == 0 and "nothing was approved" in out
    code, out, _ = run(["demo", "--offline", "--output-dir", str(tmp_path / "a")])
    assert code == 0 and "| AB-123-CD |" in out
    assert (tmp_path / "a" / "confirmed_reservations.txt").exists()


def test_rotate_output_command(tmp_path, file_settings):
    """Review M2: the supported rotation path, and the acknowledged recovery."""
    from parking_mcp.server import sink_from_settings
    from tests.helpers import entry

    code, out, _ = run(["rotate-output"], file_settings)
    assert code == 0 and "Nothing to rotate" in out
    sink = sink_from_settings(file_settings)
    sink.append(entry(1))
    sink.append(entry(2, name="Second Person"))
    code, out, _ = run(["rotate-output"], file_settings)
    assert code == 0 and "Archived 2 line(s)" in out and "2 idempotency key(s)" in out
    assert not file_settings.output_path.exists()
    sink.append(entry(3, name="Third Person"))
    sink.append(entry(4, name="Fourth Person"))
    file_settings.output_path.unlink()  # deleted by hand: fail closed
    code, _, err = run(["rotate-output"], file_settings)
    assert code == 1 and "--accept-external-change" in err
    code, out, _ = run(["rotate-output", "--accept-external-change"], file_settings)
    assert code == 0 and "no file was left" in out
    assert sink.append(entry(5, name="Fifth Person")) == "written"
    assert (
        sink.append(entry(1)) == "duplicate"
        and sink.append(entry(3, name="Third Person")) == "duplicate"
    )


def test_env_files_override(tmp_path, monkeypatch):
    """``MCP_ENV_FILES`` limits which env files a process reads (least privilege)."""
    from parking_mcp import config

    env = tmp_path / "only.env"
    env.write_text("MCP_PORT=9123\n")
    monkeypatch.setenv("MCP_ENV_FILES", str(env))
    config.get_mcp_settings.cache_clear()
    try:
        assert config.get_mcp_settings().mcp_port == 9123
        monkeypatch.setenv("MCP_ENV_FILES", "none")
        config.get_mcp_settings.cache_clear()
        assert config.env_files_override() == ()
        assert config.get_mcp_settings().mcp_port == 8765
        monkeypatch.delenv("MCP_ENV_FILES")
        assert config.env_files_override() is None
    finally:
        config.get_mcp_settings.cache_clear()
