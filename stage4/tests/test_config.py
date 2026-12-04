import pytest
from parking_bot.llm import ConfigurationError
from pydantic import SecretStr, ValidationError

from parking_pipeline import config
from parking_pipeline.config import PipelineSettings, env_files_override, require_chat_key
from tests.conftest import ADMIN_KEY, CHAT_KEY, MCP_KEY, make_settings


def test_defaults_and_own_checkpoint_file(tmp_path):
    settings = PipelineSettings(_env_file=None)
    assert settings.pipeline_record_mode == "inline"
    assert settings.pipeline_api_port == 8080 and settings.pipeline_api_host == "127.0.0.1"
    assert settings.checkpoint_db_path.endswith("stage4/var/pipeline_checkpoints.db")
    assert str(settings.checkpoint_lock_path).endswith("pipeline_checkpoints.db.owner.lock")
    files = [str(f) for f in PipelineSettings.model_config["env_file"]]
    assert [f.rsplit("/", 2)[-2] for f in files[:4]] == ["stage1", "stage2", "stage3", "stage4"]
    assert files[-1] == ".env"  # later files win: ./.env last


def test_env_files_override(tmp_path, monkeypatch):
    env_file = tmp_path / "custom.env"
    env_file.write_text("PIPELINE_API_PORT=9191\nPIPELINE_RECORD_MODE=outbox\n")
    monkeypatch.setenv("PIPELINE_ENV_FILES", f"{env_file}")
    config.get_pipeline_settings.cache_clear()
    try:
        settings = config.get_pipeline_settings()
        assert settings.pipeline_api_port == 9191 and settings.pipeline_record_mode == "outbox"
        monkeypatch.setenv("PIPELINE_ENV_FILES", "none")
        assert env_files_override() == ()
        monkeypatch.delenv("PIPELINE_ENV_FILES")
        assert env_files_override() is None
    finally:
        config.get_pipeline_settings.cache_clear()


def test_record_wait_must_be_shorter_than_the_lease(tmp_path):
    with pytest.raises(ValidationError, match="PIPELINE_RECORD_WAIT_S"):
        make_settings(tmp_path, pipeline_record_wait_s=30, mcp_send_lease_s=25)
    assert make_settings(tmp_path, pipeline_record_wait_s=5).pipeline_record_wait_s == 5


def test_chat_key_required_strong_and_distinct(tmp_path):
    assert require_chat_key(make_settings(tmp_path)) == CHAT_KEY.encode()
    with pytest.raises(ConfigurationError, match="must be set"):
        require_chat_key(make_settings(tmp_path, pipeline_chat_key=None))
    for weak in ("short", "change-me-chat-key"):
        with pytest.raises(ConfigurationError, match="too weak"):
            require_chat_key(make_settings(tmp_path, pipeline_chat_key=SecretStr(weak)))
    for reused in (ADMIN_KEY, MCP_KEY):
        with pytest.raises(ConfigurationError, match="must differ"):
            require_chat_key(make_settings(tmp_path, pipeline_chat_key=SecretStr(reused)))
