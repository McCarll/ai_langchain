"""Notifier abstraction: how approval requests reach the administrator and back."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel

from parking_admin.models import AdminMessage, Decision


class NotifierError(RuntimeError):
    """A send failed; the dispatcher retries with back-off (message is secret-free)."""


class DeliveryReceipt(BaseModel):
    channel: str
    external_id: str | None = None


class AdminReply(BaseModel):
    """Something the administrator sent back through a channel."""

    kind: Literal["button", "text"]
    text: str = ""
    decision: Decision | None = None
    reservation_id: int | None = None
    sender: str


class Notifier(Protocol):
    name: str

    def send_request(self, message: AdminMessage) -> DeliveryReceipt: ...

    def send_text(self, text: str) -> None: ...

    def mark_decided(self, external_id: str | None, text: str) -> None: ...


class InboundSource(Protocol):
    def poll_once(self) -> list[AdminReply]: ...
