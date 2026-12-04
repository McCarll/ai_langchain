import pytest
from pydantic import SecretStr, ValidationError

from parking_admin.config import STAGE2_ROOT, AdminSettings, get_admin_settings


def test_defaults_are_safe_and_hermetic():
    settings = AdminSettings(_env_file=None)
    assert settings.admin_notifier == "console"
    assert settings.admin_api_key is None
    assert settings.admin_include_full_name is False
    assert settings.admin_reminder_after_s < settings.admin_decision_timeout_s
    assert settings.checkpoint_db_path.startswith(str(STAGE2_ROOT))  # not stage 1's file


def test_telegram_requires_token_and_chat_id():
    with pytest.raises(ValidationError, match="TELEGRAM_BOT_TOKEN"):
        AdminSettings(_env_file=None, admin_notifier="telegram")
    ok = AdminSettings(
        _env_file=None,
        admin_notifier="telegram",
        telegram_bot_token=SecretStr("123:abc"),
        telegram_admin_chat_id=42,
    )
    assert ok.telegram_admin_chat_id == 42


def test_timing_validation():
    with pytest.raises(ValidationError, match="REMINDER"):
        AdminSettings(_env_file=None, admin_decision_timeout_s=60, admin_reminder_after_s=60)
    with pytest.raises(ValidationError, match="AUTO_REJECT"):
        AdminSettings(_env_file=None, admin_decision_timeout_s=600, admin_auto_reject_after_s=60)


def test_secrets_not_in_repr_and_env_is_read(monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "super-secret-key")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "999:token-value")
    settings = AdminSettings(_env_file=None)
    assert settings.admin_api_key.get_secret_value() == "super-secret-key"
    assert "super-secret-key" not in repr(settings) and "token-value" not in repr(settings)
    get_admin_settings.cache_clear()
    try:
        assert isinstance(get_admin_settings(), AdminSettings)
    finally:
        get_admin_settings.cache_clear()
