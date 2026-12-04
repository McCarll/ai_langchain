"""Stage 3 settings: stage 1 + stage 2 settings plus the MCP export.

Env files are read in this order (later files win): ``stage1/.env``, ``stage2/.env``,
``stage3/.env``, ``./.env``. ``MCP_ENV_FILES`` (a comma list of paths, or ``none``)
replaces that list, e.g. ``MCP_ENV_FILES=stage3/.env parking-mcp serve-mcp`` so that a
local MCP server does not load the OpenAI key, the Telegram token or ``ADMIN_API_KEY``
(least privilege; the compose ``mcp-server`` gets only ``stage3/.env`` anyway). The MCP
server (``parking-mcp serve-mcp``) and the admin process (``parking-mcp serve-admin``)
share ``MCP_API_KEY``.
"""

from __future__ import annotations

import ipaddress
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from parking_admin.api import PLACEHOLDER_KEYS
from parking_admin.config import STAGE2_ROOT, AdminSettings
from parking_bot.config import STAGE1_ROOT
from parking_bot.llm import ConfigurationError
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import NoDecode, SettingsConfigDict

logger = logging.getLogger(__name__)
ENV_FILES_VARIABLE = "MCP_ENV_FILES"

# Editable install: <stage3>/src/parking_mcp/config.py -> <stage3>.
STAGE3_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_FILE = STAGE3_ROOT / "var" / "confirmed_reservations.txt"
MIN_MCP_KEY_LENGTH = 32
MCP_PLACEHOLDER_KEYS = PLACEHOLDER_KEYS | {"change-me-mcp-key", "mcp", "token", "password"}
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
FILE_MODES = {"0600": 0o600, "0640": 0o640}

CommaList = Annotated[list[str], NoDecode]


class McpSettings(AdminSettings):
    model_config = SettingsConfigDict(
        env_file=(STAGE1_ROOT / ".env", STAGE2_ROOT / ".env", STAGE3_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    # --- export mode / client ---------------------------------------------------
    #: mcp = through the MCP server; file = direct function call (no server); off = none
    mcp_export_mode: Literal["mcp", "file", "off"] = "mcp"
    mcp_server_url: str = "http://127.0.0.1:8765/mcp"
    mcp_api_key: SecretStr | None = None
    #: accepted by the server too while clients move to a new key (rotation)
    mcp_api_key_previous: SecretStr | None = None
    mcp_client_timeout_s: float = Field(default=10.0, gt=0, le=120)
    mcp_fallback_to_file: bool = False
    mcp_fallback_after_attempts: int = Field(default=3, ge=1)

    # --- server -------------------------------------------------------------------
    mcp_host: str = "127.0.0.1"
    mcp_port: int = Field(default=8765, ge=1, le=65535)
    #: extra Host header values, e.g. ``mcp-server:8765`` (loopback is always allowed)
    mcp_allowed_hosts: CommaList = Field(default_factory=list)
    #: browser origins allowed to call the server; empty = refuse any Origin header
    mcp_allowed_origins: CommaList = Field(default_factory=list)
    mcp_output_file: str = str(DEFAULT_OUTPUT_FILE)
    mcp_file_mode: Literal["0600", "0640"] = "0600"
    mcp_file_header: bool = False
    mcp_max_body_bytes: int = Field(default=16384, ge=1024, le=1_048_576)
    mcp_max_file_bytes: int = Field(default=104_857_600, ge=1024)
    #: HTTP requests (one write = initialize + notification + call: ~3 requests)
    mcp_rate_limit_per_min: int = Field(default=600, ge=1)
    mcp_auth_fail_per_min: int = Field(default=10, ge=1)
    mcp_lock_timeout_s: float = Field(default=10.0, gt=0)

    # --- exporter (admin process) ------------------------------------------------------
    mcp_export_batch: int = Field(default=10, ge=1, le=100)
    mcp_reconcile_lookback_h: int = Field(default=24, ge=1)
    #: consecutive failures after which a row is "failed" (degraded, still retried);
    #: the back-off is capped by ADMIN_RETRY_MAX_BACKOFF_S
    mcp_max_send_attempts: int = Field(default=5, ge=1)
    mcp_send_lease_s: int = Field(default=120, ge=10)

    @field_validator("mcp_allowed_hosts", "mcp_allowed_origins", mode="before")
    @classmethod
    def _split_comma_list(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @model_validator(mode="after")
    def _lease_outlives_a_call(self) -> McpSettings:
        if self.mcp_send_lease_s <= 2 * self.mcp_client_timeout_s:
            raise ValueError("MCP_SEND_LEASE_S must exceed twice MCP_CLIENT_TIMEOUT_S")
        return self

    @property
    def output_path(self) -> Path:
        return Path(self.mcp_output_file).expanduser().resolve()

    @property
    def file_mode(self) -> int:
        return FILE_MODES[self.mcp_file_mode]


def _secret(value: SecretStr | None) -> str:
    return value.get_secret_value() if value is not None else ""


def _check_key(name: str, key: str, settings: McpSettings) -> None:
    if len(key) < MIN_MCP_KEY_LENGTH or key.lower() in MCP_PLACEHOLDER_KEYS:
        raise ConfigurationError(
            f"{name} is too weak: use a random value of at least {MIN_MCP_KEY_LENGTH} "
            "characters, not a placeholder"
        )
    if key == _secret(settings.admin_api_key):
        raise ConfigurationError(f"{name} must differ from ADMIN_API_KEY (separate identities)")


def require_mcp_key(settings: McpSettings) -> bytes:
    """The MCP key; ``ConfigurationError`` if missing, weak or equal to the admin key."""
    key = _secret(settings.mcp_api_key)
    if not key:
        raise ConfigurationError(
            "MCP_API_KEY must be set (e.g. in stage3/.env); generate one with: "
            'python -c "import secrets; print(secrets.token_urlsafe(48))"'
        )
    _check_key("MCP_API_KEY", key, settings)
    return key.encode()


def accepted_keys(settings: McpSettings) -> list[bytes]:
    """Keys the server accepts: the current one and, during rotation, the previous one."""
    keys = [require_mcp_key(settings)]
    previous = _secret(settings.mcp_api_key_previous)
    if previous:
        _check_key("MCP_API_KEY_PREVIOUS", previous, settings)
        keys.append(previous.encode())
    return keys


def is_loopback(host: str) -> bool:
    if host in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def is_private_endpoint(url: str) -> bool:
    """``https``, or ``http`` to loopback, a private IP or a single-label host name
    (a compose service such as ``mcp-server``): the key does not cross a public net."""
    parts = urlsplit(url)
    if parts.scheme == "https":
        return True
    host = parts.hostname or ""
    if is_loopback(host) or (host and "." not in host and ":" not in host):
        return True
    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return False


def warn_if_plain_http(settings: McpSettings) -> None:
    if not is_private_endpoint(settings.mcp_server_url):
        logger.warning(
            "MCP_SERVER_URL uses plain http to a non-local host: the Bearer key would "
            "travel unencrypted; put a TLS reverse proxy in front and use https"
        )


def check_server_settings(settings: McpSettings) -> None:
    """Start-up refusals of the MCP server (bind, key, output path)."""
    accepted_keys(settings)
    if not is_loopback(settings.mcp_host) and not settings.mcp_allowed_hosts:
        raise ConfigurationError(
            f"MCP_HOST={settings.mcp_host} is not a loopback address: set MCP_ALLOWED_HOSTS "
            "(e.g. mcp-server:8765) so that only expected Host headers are served"
        )
    path = Path(settings.mcp_output_file).expanduser()
    if path.is_symlink():
        raise ConfigurationError("MCP_OUTPUT_FILE must not be a symbolic link")
    if path.exists() and not path.is_file():
        raise ConfigurationError("MCP_OUTPUT_FILE must be a regular file path")


def env_files_override() -> tuple[str, ...] | None:
    """The ``MCP_ENV_FILES`` list (``()`` = no env file), ``None`` when unset."""
    raw = os.environ.get(ENV_FILES_VARIABLE)
    if raw is None:
        return None
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return tuple(item for item in items if item.lower() != "none")


@lru_cache(maxsize=1)
def get_mcp_settings() -> McpSettings:
    files = env_files_override()
    if files is None:
        return McpSettings()
    return McpSettings(_env_file=files or None)
