import pytest
from parking_bot.llm import ConfigurationError
from pydantic import SecretStr

from parking_mcp.config import (
    STAGE3_ROOT,
    McpSettings,
    accepted_keys,
    check_server_settings,
    get_mcp_settings,
    is_loopback,
    require_mcp_key,
)
from tests.conftest import ADMIN_KEY, MCP_KEY, make_settings


def test_defaults_are_safe():
    settings = McpSettings(_env_file=None)
    assert settings.mcp_export_mode == "mcp"
    assert settings.mcp_host == "127.0.0.1"
    assert settings.mcp_allowed_origins == []
    assert settings.mcp_file_mode == "0600" and settings.file_mode == 0o600
    assert settings.mcp_output_file.startswith(str(STAGE3_ROOT))
    assert settings.mcp_fallback_to_file is False


@pytest.mark.parametrize(
    ("key", "match"),
    [(None, "must be set"), ("short", "too weak"), ("change-me", "too weak")],
)
def test_weak_or_missing_key_refused(tmp_path, key, match):
    settings = make_settings(tmp_path, mcp_api_key=SecretStr(key) if key else None)
    with pytest.raises(ConfigurationError, match=match):
        require_mcp_key(settings)


def test_key_equal_to_admin_key_refused(tmp_path):
    same = ADMIN_KEY * 2
    settings = make_settings(tmp_path, admin_api_key=SecretStr(same), mcp_api_key=SecretStr(same))
    with pytest.raises(ConfigurationError, match="differ"):
        require_mcp_key(settings)


def test_rotation_accepts_previous_key(tmp_path):
    previous = "previous-key-" + "p" * 30
    settings = make_settings(tmp_path, mcp_api_key_previous=SecretStr(previous))
    assert accepted_keys(settings) == [MCP_KEY.encode(), previous.encode()]
    weak = make_settings(tmp_path, mcp_api_key_previous=SecretStr("old"))
    with pytest.raises(ConfigurationError, match="PREVIOUS"):
        accepted_keys(weak)


def test_non_loopback_bind_needs_allowed_hosts(tmp_path):
    with pytest.raises(ConfigurationError, match="MCP_ALLOWED_HOSTS"):
        check_server_settings(make_settings(tmp_path, mcp_host="0.0.0.0"))
    check_server_settings(
        make_settings(tmp_path, mcp_host="0.0.0.0", mcp_allowed_hosts=["mcp-server:8765"])
    )


def test_output_path_must_be_a_regular_file(tmp_path):
    with pytest.raises(ConfigurationError, match="regular file"):
        check_server_settings(make_settings(tmp_path, mcp_output_file=str(tmp_path)))
    target = tmp_path / "real.txt"
    target.write_text("")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    with pytest.raises(ConfigurationError, match="symbolic link"):
        check_server_settings(make_settings(tmp_path, mcp_output_file=str(link)))


def test_env_comma_lists_and_secret_repr(monkeypatch):
    monkeypatch.setenv("MCP_ALLOWED_HOSTS", "mcp-server:8765, localhost:8765")
    monkeypatch.setenv("MCP_API_KEY", MCP_KEY)
    monkeypatch.setenv("MCP_FILE_MODE", "0640")
    settings = McpSettings(_env_file=None)
    assert settings.mcp_allowed_hosts == ["mcp-server:8765", "localhost:8765"]
    assert settings.file_mode == 0o640
    assert MCP_KEY not in repr(settings)
    get_mcp_settings.cache_clear()
    try:
        assert isinstance(get_mcp_settings(), McpSettings)
    finally:
        get_mcp_settings.cache_clear()


def test_invalid_file_mode_rejected(monkeypatch):
    monkeypatch.setenv("MCP_FILE_MODE", "0666")
    with pytest.raises(ValueError, match=r"MCP_FILE_MODE|mcp_file_mode"):
        McpSettings(_env_file=None)


@pytest.mark.parametrize(
    ("host", "expected"),
    [("127.0.0.1", True), ("localhost", True), ("::1", True), ("0.0.0.0", False), ("x", False)],
)
def test_is_loopback(host, expected):
    assert is_loopback(host) is expected


def test_lease_must_outlive_a_client_call(tmp_path):
    with pytest.raises(ValueError, match="LEASE"):
        make_settings(tmp_path, mcp_client_timeout_s=60, mcp_send_lease_s=100)
