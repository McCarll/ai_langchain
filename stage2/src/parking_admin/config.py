"""Stage 2 settings: everything from stage 1 (``Settings``) plus the admin channel.

One ``.env`` serves both stages: ``stage1/.env`` is read first (LLM key, database),
then ``stage2/.env`` and finally ``./.env`` (later files win).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from parking_bot.config import STAGE1_ROOT, Settings
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import SettingsConfigDict

# Editable install: <stage2>/src/parking_admin/config.py -> <stage2>.
STAGE2_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STAGE2_VAR = STAGE2_ROOT / "var"


class AdminSettings(Settings):
    model_config = SettingsConfigDict(
        env_file=(STAGE1_ROOT / ".env", STAGE2_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    #: The HITL graph has a different state shape than stage 1: own checkpoint file.
    checkpoint_db_path: str = str(DEFAULT_STAGE2_VAR / "hitl_checkpoints.db")

    # --- REST API ------------------------------------------------------------
    admin_api_key: SecretStr | None = Field(default=None, description="X-API-Key for /admin/*")
    admin_api_host: str = "127.0.0.1"
    admin_api_port: int = Field(default=8000, ge=1, le=65535)

    # --- notifier ------------------------------------------------------------
    admin_notifier: Literal["console", "telegram"] = "console"
    telegram_bot_token: SecretStr | None = None
    telegram_admin_chat_id: int | None = Field(
        default=None, description="The only Telegram chat whose replies are obeyed."
    )
    telegram_api_base: str = "https://api.telegram.org"

    # --- timing ----------------------------------------------------------------
    admin_decision_timeout_s: int = Field(default=900, ge=1)
    admin_reminder_after_s: int = Field(default=300, ge=1)
    admin_auto_reject_after_s: int = Field(default=0, ge=0, description="0 = disabled")
    admin_sweep_interval_s: float = Field(default=2.0, gt=0)
    admin_notice_poll_s: float = Field(default=2.0, gt=0)
    #: consecutive send failures after which a request counts as "failed" (degraded
    #: health, ERROR log); it is still retried every ADMIN_RETRY_MAX_BACKOFF_S
    admin_max_send_attempts: int = Field(default=5, ge=1)
    admin_retry_max_backoff_s: int = Field(default=60, ge=1, le=3600)

    # --- agent / privacy --------------------------------------------------------
    admin_include_full_name: bool = False
    admin_llm_enabled: bool = Field(
        default=True, description="LLM tool-calling agent for free-text admin messages."
    )
    admin_agent_max_rounds: int = Field(default=4, ge=1, le=8)
    #: how long an agent-prepared decision waits for "confirm <id>"
    admin_proposal_ttl_s: int = Field(default=600, ge=30)

    @model_validator(mode="after")
    def _check_admin_settings(self) -> AdminSettings:
        if self.admin_notifier == "telegram" and (
            self.telegram_bot_token is None or self.telegram_admin_chat_id is None
        ):
            raise ValueError(
                "ADMIN_NOTIFIER=telegram needs TELEGRAM_BOT_TOKEN and TELEGRAM_ADMIN_CHAT_ID"
            )
        if self.admin_reminder_after_s >= self.admin_decision_timeout_s:
            raise ValueError("ADMIN_REMINDER_AFTER_S must be smaller than the decision timeout")
        if 0 < self.admin_auto_reject_after_s < self.admin_decision_timeout_s:
            raise ValueError("ADMIN_AUTO_REJECT_AFTER_S must not be shorter than the timeout")
        return self


@lru_cache(maxsize=1)
def get_admin_settings() -> AdminSettings:
    return AdminSettings()
