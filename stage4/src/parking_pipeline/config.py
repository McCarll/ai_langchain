"""Stage 4 settings: stages 1-3 plus the orchestrator (customer chat API, recording).

Env files are read in this order (later files win): ``stage1/.env``, ``stage2/.env``,
``stage3/.env``, ``stage4/.env``, ``./.env``. ``PIPELINE_ENV_FILES`` (a comma list of
paths, or ``none``) replaces that list, like stage 3's ``MCP_ENV_FILES``.

The orchestrator (``parking-pipeline serve``) holds three distinct keys:
``ADMIN_API_KEY`` (admin REST API), ``MCP_API_KEY`` (client of the MCP server) and
``PIPELINE_CHAT_KEY`` (customer chat API, ``X-Chat-Key``). Conversation tokens are
signed with ``PIPELINE_THREAD_SECRET`` (default: derived from ``ADMIN_API_KEY``).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from parking_admin.api import PLACEHOLDER_KEYS
from parking_admin.config import STAGE2_ROOT
from parking_bot.config import STAGE1_ROOT
from parking_bot.llm import ConfigurationError
from parking_mcp.config import STAGE3_ROOT, McpSettings
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import SettingsConfigDict

ENV_FILES_VARIABLE = "PIPELINE_ENV_FILES"

# Editable install: <stage4>/src/parking_pipeline/config.py -> <stage4>.
STAGE4_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VAR = STAGE4_ROOT / "var"
MIN_CHAT_KEY_LENGTH = 16
CHAT_PLACEHOLDER_KEYS = PLACEHOLDER_KEYS | {"change-me-chat-key", "chat", "customer"}
THREAD_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
RecordMode = Literal["inline", "outbox"]


class PipelineSettings(McpSettings):
    model_config = SettingsConfigDict(
        env_file=(
            STAGE1_ROOT / ".env",
            STAGE2_ROOT / ".env",
            STAGE3_ROOT / ".env",
            STAGE4_ROOT / ".env",
            ".env",
        ),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    #: the pipeline graph has more state than stage 2's: own checkpoint file
    checkpoint_db_path: str = str(DEFAULT_VAR / "pipeline_checkpoints.db")

    # --- orchestrator API ---------------------------------------------------------
    pipeline_api_host: str = "127.0.0.1"
    pipeline_api_port: int = Field(default=8080, ge=1, le=65535)
    pipeline_chat_key: SecretStr | None = Field(
        default=None, description="X-Chat-Key of the customer chat API"
    )
    #: MAC key of the server-issued conversation tokens (default: derived from
    #: ADMIN_API_KEY); never the chat key, which every customer client holds
    pipeline_thread_secret: SecretStr | None = None
    #: per conversation (``POST /chat`` and notice polls counted separately)
    pipeline_chat_rate_per_min: int = Field(default=120, ge=1)
    #: all chat requests of all customers together (one chat key = one client)
    pipeline_chat_global_rate_per_min: int = Field(default=3000, ge=1)
    #: new conversations per minute, all customers together
    pipeline_chat_sessions_per_min: int = Field(default=120, ge=1)
    pipeline_chat_max_message_chars: int = Field(default=1000, ge=10, le=10_000)
    #: requests with a larger body are refused (413) before JSON parsing
    pipeline_max_body_bytes: int = Field(default=16_384, ge=1024, le=1_048_576)
    #: the public ``/pipeline/health`` answer is cached this long
    pipeline_health_cache_s: float = Field(default=2.0, ge=0, le=60)
    #: serve ``/docs`` + ``/openapi.json`` without a key (development only); the
    #: schema is always available at ``/admin/pipeline/openapi.json`` with X-API-Key
    pipeline_api_docs: bool = False

    # --- recording node -----------------------------------------------------------
    #: inline = this process writes through the MCP client (``serve``); outbox = it
    #: only queues and waits for the admin worker (embedded chat: no MCP key needed)
    pipeline_record_mode: RecordMode = "inline"
    pipeline_record_wait_s: float = Field(default=5.0, gt=0, le=60)
    pipeline_record_poll_s: float = Field(default=0.1, gt=0, le=5)
    pipeline_record_workers: int = Field(default=4, ge=1, le=32)

    # --- resumer / observability --------------------------------------------------------
    pipeline_resume_interval_s: float = Field(default=2.0, gt=0)
    pipeline_open_thread_lookback_h: int = Field(default=48, ge=1)
    pipeline_log_json: bool = False

    @model_validator(mode="after")
    def _record_wait_shorter_than_lease(self) -> PipelineSettings:
        if self.pipeline_record_wait_s >= self.mcp_send_lease_s:
            raise ValueError("PIPELINE_RECORD_WAIT_S must be shorter than MCP_SEND_LEASE_S")
        return self

    @property
    def checkpoint_lock_path(self) -> Path:
        return Path(f"{self.checkpoint_db_path}.owner.lock")


def secret_value(value: SecretStr | None) -> str:
    return value.get_secret_value() if value is not None else ""


def require_chat_key(settings: PipelineSettings) -> bytes:
    """The customer chat key; ``ConfigurationError`` if missing, weak or reused."""
    key = secret_value(settings.pipeline_chat_key)
    if not key:
        raise ConfigurationError(
            "PIPELINE_CHAT_KEY must be set to run the customer chat API (e.g. in "
            'stage4/.env); generate one with: python -c "import secrets; '
            'print(secrets.token_urlsafe(24))"'
        )
    if len(key) < MIN_CHAT_KEY_LENGTH or key.lower() in CHAT_PLACEHOLDER_KEYS:
        raise ConfigurationError(
            f"PIPELINE_CHAT_KEY is too weak: use a random value of at least "
            f"{MIN_CHAT_KEY_LENGTH} characters, not a placeholder"
        )
    if key in (secret_value(settings.admin_api_key), secret_value(settings.mcp_api_key)):
        raise ConfigurationError(
            "PIPELINE_CHAT_KEY must differ from ADMIN_API_KEY and MCP_API_KEY "
            "(customers must never hold an admin or MCP credential)"
        )
    return key.encode()


def env_files_override() -> tuple[str, ...] | None:
    """The ``PIPELINE_ENV_FILES`` list (``()`` = no env file), ``None`` when unset."""
    raw = os.environ.get(ENV_FILES_VARIABLE)
    if raw is None:
        return None
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return tuple(item for item in items if item.lower() != "none")


@lru_cache(maxsize=1)
def get_pipeline_settings() -> PipelineSettings:
    files = env_files_override()
    if files is None:
        return PipelineSettings()
    return PipelineSettings(_env_file=files or None)
