"""Default, zero-account notifier: prints requests to a terminal (the ``serve`` window)."""

from __future__ import annotations

import sys
import threading
from typing import TextIO

from parking_admin.models import AdminMessage
from parking_admin.notifier.base import DeliveryReceipt


class ConsoleNotifier:
    name = "console"

    def __init__(self, out: TextIO | None = None) -> None:
        self._out = out
        self._lock = threading.Lock()
        self.sent: list[AdminMessage] = []
        self.texts: list[str] = []

    def _print(self, text: str) -> None:
        with self._lock:
            print(text, file=self._out or sys.stdout, flush=True)

    def send_request(self, message: AdminMessage) -> DeliveryReceipt:
        self.sent.append(message)
        body = "\n".join(f"  {line}" for line in message.text.splitlines())
        self._print(f"[ADMIN CONSOLE]\n{body}")
        return DeliveryReceipt(channel=self.name, external_id=str(message.reservation_id))

    def send_text(self, text: str) -> None:
        self.texts.append(text)
        self._print(f"[ADMIN CONSOLE] {text}")

    def mark_decided(self, external_id: str | None, text: str) -> None:
        """Nothing to edit in a terminal: just print the confirmation."""
        self.texts.append(text)
        self._print(f"[ADMIN CONSOLE] {text}")
