"""Optional Telegram channel: outbound ``sendMessage`` + inbound long polling.

* No webhook / public URL: replies are fetched with ``getUpdates`` long polling.
* Only the configured *private* admin chat is obeyed (chat id == sender id, for
  buttons and text alike); other updates are dropped (counted, never logged with
  content). Group chats are not supported.
* Updates are acknowledged when fetched (at most once); the worker tells the admin
  when handling a reply failed.
* The bot token lives only inside the ``httpx.Client`` base URL. httpx logs full URLs at
  INFO level, so its loggers are pinned to WARNING, and every error text is redacted.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx
from pydantic import SecretStr

from parking_admin.models import AdminMessage
from parking_admin.notifier.base import AdminReply, DeliveryReceipt, NotifierError
from parking_admin.sanitize import redact_secrets

logger = logging.getLogger(__name__)
for _name in ("httpx", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)

_CALLBACK_RE = re.compile(r"^([ar]):(\d{1,9})$")
_RETRYABLE = {429, 500, 502, 503, 504}


class TelegramNotifier:
    name = "telegram"

    def __init__(
        self,
        token: SecretStr,
        chat_id: int,
        *,
        api_base: str = "https://api.telegram.org",
        client: httpx.Client | None = None,
        poll_timeout: int = 20,
    ) -> None:
        self._token = token.get_secret_value()
        self.chat_id = chat_id
        self._poll_timeout = poll_timeout
        self._offset: int | None = None
        self.dropped_updates = 0
        base_url = f"{api_base.rstrip('/')}/bot{self._token}/"
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=poll_timeout + 10)
        self._client.base_url = httpx.URL(base_url)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    # ------------------------------------------------------------------ HTTP
    def _call(self, method: str, payload: dict[str, Any]) -> Any:
        try:
            response = self._client.post(method, json=payload)
        except httpx.HTTPError as exc:
            raise NotifierError(
                f"telegram {method} failed: {redact_secrets(str(exc), [self._token])}"
            ) from None
        if response.status_code in _RETRYABLE:
            raise NotifierError(f"telegram {method}: HTTP {response.status_code}")
        try:
            body = response.json()
        except ValueError:
            raise NotifierError(f"telegram {method}: invalid JSON response") from None
        if not body.get("ok"):
            description = redact_secrets(str(body.get("description", "")), [self._token])
            raise NotifierError(f"telegram {method}: {description[:200]}")
        return body.get("result")

    # -------------------------------------------------------------- outbound
    def send_request(self, message: AdminMessage) -> DeliveryReceipt:
        keyboard = [[{"text": label, "callback_data": data}] for label, data in message.buttons]
        result = self._call(
            "sendMessage",
            {
                "chat_id": self.chat_id,
                "text": message.html,
                "parse_mode": "HTML",
                "reply_markup": {"inline_keyboard": keyboard},
            },
        )
        message_id = (result or {}).get("message_id")
        external_id = None if message_id is None else str(message_id)
        return DeliveryReceipt(channel=self.name, external_id=external_id)

    def send_text(self, text: str) -> None:
        self._call("sendMessage", {"chat_id": self.chat_id, "text": text})

    def mark_decided(self, external_id: str | None, text: str) -> None:
        """Remove the buttons of the original request, then confirm in the chat."""
        if external_id is not None:
            try:
                self._call(
                    "editMessageReplyMarkup",
                    {
                        "chat_id": self.chat_id,
                        "message_id": int(external_id),
                        "reply_markup": {"inline_keyboard": []},
                    },
                )
            except NotifierError:  # message too old / already edited: not important
                logger.info("Could not remove buttons of a decided request")
        self.send_text(text)

    # --------------------------------------------------------------- inbound
    def _allowed(self, *ids: Any) -> bool:
        return all(i == self.chat_id for i in ids)

    def poll_once(self) -> list[AdminReply]:
        payload: dict[str, Any] = {
            "timeout": self._poll_timeout,
            "allowed_updates": ["message", "callback_query"],
        }
        if self._offset is not None:
            payload["offset"] = self._offset
        updates = self._call("getUpdates", payload) or []
        replies: list[AdminReply] = []
        dropped = 0
        for update in updates:
            self._offset = max(self._offset or 0, int(update.get("update_id", 0)) + 1)
            reply = self._parse(update)
            if reply is None:
                dropped += 1
            else:
                replies.append(reply)
        if dropped:
            self.dropped_updates += dropped
            logger.warning("Dropped %d Telegram update(s) from other chats/unknown types", dropped)
        return replies

    def _parse(self, update: dict[str, Any]) -> AdminReply | None:
        if callback := update.get("callback_query"):
            sender = (callback.get("from") or {}).get("id")
            chat = ((callback.get("message") or {}).get("chat") or {}).get("id")
            if not self._allowed(sender, chat):
                return None
            self._answer_callback(str(callback.get("id", "")))
            match = _CALLBACK_RE.match(str(callback.get("data", "")))
            if match is None:
                return None
            return AdminReply(
                kind="button",
                decision="approve" if match.group(1) == "a" else "reject",
                reservation_id=int(match.group(2)),
                sender=f"telegram:{sender}",
            )
        if message := update.get("message"):
            chat = (message.get("chat") or {}).get("id")
            sender = (message.get("from") or {}).get("id")
            text = message.get("text")
            if not self._allowed(sender, chat) or not isinstance(text, str):
                return None
            return AdminReply(kind="text", text=text[:500], sender=f"telegram:{sender}")
        return None

    def _answer_callback(self, callback_id: str) -> None:
        try:
            self._call("answerCallbackQuery", {"callback_query_id": callback_id})
        except NotifierError:
            logger.info("answerCallbackQuery failed (ignored)")
