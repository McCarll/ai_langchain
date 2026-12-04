"""Create the configured notifier (console by default)."""

from __future__ import annotations

from collections.abc import Callable

import httpx

from parking_admin.config import AdminSettings
from parking_admin.notifier.base import Notifier
from parking_admin.notifier.console import ConsoleNotifier
from parking_admin.notifier.telegram import TelegramNotifier


def create_notifier(
    settings: AdminSettings, *, client: httpx.Client | None = None
) -> tuple[Notifier, Callable[[], None]]:
    if settings.admin_notifier == "telegram":
        assert settings.telegram_bot_token is not None  # enforced by AdminSettings
        assert settings.telegram_admin_chat_id is not None
        telegram = TelegramNotifier(
            settings.telegram_bot_token,
            settings.telegram_admin_chat_id,
            api_base=settings.telegram_api_base,
            client=client,
        )
        return telegram, telegram.close
    return ConsoleNotifier(), lambda: None
