"""Admin notification channels (console by default, Telegram optional)."""

from parking_admin.notifier.base import (
    AdminReply,
    DeliveryReceipt,
    InboundSource,
    Notifier,
    NotifierError,
)
from parking_admin.notifier.console import ConsoleNotifier

__all__ = [
    "AdminReply",
    "ConsoleNotifier",
    "DeliveryReceipt",
    "InboundSource",
    "Notifier",
    "NotifierError",
]
