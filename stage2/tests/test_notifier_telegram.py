import logging

import httpx
import pytest
from pydantic import SecretStr

from parking_admin.messages import compose_admin_message
from parking_admin.notifier import NotifierError
from parking_admin.notifier.telegram import TelegramNotifier
from tests.fakes import ADMIN_CHAT, TELEGRAM_TOKEN, FakeTelegram, callback_update, text_update
from tests.test_messages import _request


@pytest.fixture
def fake() -> FakeTelegram:
    return FakeTelegram()


@pytest.fixture
def telegram(fake):
    client = fake.client()
    notifier = TelegramNotifier(SecretStr(TELEGRAM_TOKEN), ADMIN_CHAT, client=client)
    yield notifier
    client.close()


def test_send_request_payload_and_token_never_logged(telegram, fake, caplog):
    caplog.set_level(logging.DEBUG)
    receipt = telegram.send_request(compose_admin_message(_request(first_name="<i>Eve</i>")))
    (payload,) = fake.sent("sendMessage")
    assert payload["chat_id"] == ADMIN_CHAT and payload["parse_mode"] == "HTML"
    assert "&lt;i&gt;Eve&lt;/i&gt;" in payload["text"]
    assert payload["reply_markup"] == {
        "inline_keyboard": [
            [{"text": "Approve #7", "callback_data": "a:7"}],
            [{"text": "Reject #7", "callback_data": "r:7"}],
        ]
    }
    assert receipt.channel == "telegram" and receipt.external_id == "101"
    assert TELEGRAM_TOKEN not in caplog.text


def test_button_callback_becomes_decision_and_foreign_chats_are_dropped(telegram, fake, caplog):
    fake.updates.append(
        [
            callback_update(10, "a:7"),
            callback_update(11, "r:8", chat=999),
            text_update(12, "hi", chat=1),
        ]
    )
    (reply,) = telegram.poll_once()
    assert (reply.kind, reply.decision, reply.reservation_id) == ("button", "approve", 7)
    assert reply.sender == f"telegram:{ADMIN_CHAT}"
    assert telegram.dropped_updates == 2 and "Dropped 2" in caplog.text
    assert fake.sent("answerCallbackQuery") == [{"callback_query_id": "cb10"}]
    fake.updates.append([])
    telegram.poll_once()
    assert fake.sent("getUpdates")[-1]["offset"] == 13  # acknowledged


def test_text_reply_and_unknown_updates(telegram, fake):
    fake.updates.append(
        [text_update(1, "reject 7 we are full"), {"update_id": 2}, callback_update(3, "zz")]
    )
    (reply,) = telegram.poll_once()
    assert reply.kind == "text" and reply.text == "reject 7 we are full"


def test_group_chat_members_are_not_obeyed(telegram, fake):
    """Only the private admin chat counts: text from another sender in that chat id
    (a group) is dropped like a foreign button tap."""
    group_text = text_update(4, "approve 7")
    group_text["message"]["from"] = {"id": 777}
    fake.updates.append([group_text])
    assert telegram.poll_once() == [] and telegram.dropped_updates == 1


def test_http_errors_raise_redacted_notifier_error(fake):
    fake.fail_with = 429
    client = fake.client()
    notifier = TelegramNotifier(SecretStr(TELEGRAM_TOKEN), ADMIN_CHAT, client=client)
    with pytest.raises(NotifierError, match="HTTP 429"):
        notifier.send_text("x")

    def broken(request):
        raise httpx.ConnectError(f"cannot reach {request.url}")

    broken_client = httpx.Client(transport=httpx.MockTransport(broken))
    offline = TelegramNotifier(SecretStr(TELEGRAM_TOKEN), ADMIN_CHAT, client=broken_client)
    with pytest.raises(NotifierError) as info:
        offline.send_text("x")
    assert TELEGRAM_TOKEN not in str(info.value) and "***" in str(info.value)
    client.close()
    broken_client.close()


def test_api_level_errors_and_invalid_json(fake):
    def handler(request):
        if request.url.path.endswith("sendMessage"):
            return httpx.Response(200, json={"ok": False, "description": f"bad {TELEGRAM_TOKEN}"})
        return httpx.Response(200, content=b"not json")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    notifier = TelegramNotifier(SecretStr(TELEGRAM_TOKEN), ADMIN_CHAT, client=client)
    with pytest.raises(NotifierError) as info:
        notifier.send_text("x")
    assert TELEGRAM_TOKEN not in str(info.value)
    with pytest.raises(NotifierError, match="invalid JSON"):
        notifier.poll_once()
    client.close()


def test_mark_decided_removes_buttons_even_if_edit_fails(telegram, fake):
    telegram.mark_decided("101", "Request #7 approved (rest).")
    assert fake.sent("editMessageReplyMarkup")[0]["reply_markup"] == {"inline_keyboard": []}
    assert fake.sent("sendMessage")[-1]["text"] == "Request #7 approved (rest)."

    def handler(request):
        if request.url.path.endswith("editMessageReplyMarkup"):
            return httpx.Response(400, json={"ok": False, "description": "too old"})
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    TelegramNotifier(SecretStr(TELEGRAM_TOKEN), ADMIN_CHAT, client=client).mark_decided("1", "ok")
    client.close()
