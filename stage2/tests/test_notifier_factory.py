import pytest
from pydantic import SecretStr, ValidationError

from parking_admin.notifier import AdminReply, ConsoleNotifier, Notifier
from parking_admin.notifier.factory import create_notifier
from parking_admin.notifier.telegram import TelegramNotifier
from tests.conftest import make_settings
from tests.fakes import ADMIN_CHAT, TELEGRAM_TOKEN, FakeTelegram


def test_factory_builds_configured_notifier(tmp_path):
    fake = FakeTelegram()
    console, close = create_notifier(make_settings(tmp_path))
    assert isinstance(console, ConsoleNotifier)
    close()
    settings = make_settings(
        tmp_path,
        admin_notifier="telegram",
        telegram_bot_token=SecretStr(TELEGRAM_TOKEN),
        telegram_admin_chat_id=ADMIN_CHAT,
    )
    client = fake.client()
    telegram, close = create_notifier(settings, client=client)
    assert isinstance(telegram, TelegramNotifier) and telegram.chat_id == ADMIN_CHAT
    close()  # injected client: owned by the caller, still usable
    assert not client.is_closed
    client.close()
    own, close_own = create_notifier(settings)
    close_own()
    assert own.name == "telegram"


def test_notifiers_satisfy_the_protocol_and_replies_are_validated():
    def accepts(notifier: Notifier) -> str:
        return notifier.name

    assert accepts(ConsoleNotifier()) == "console"
    reply = AdminReply(kind="button", decision="approve", reservation_id=7, sender="t:1")
    assert reply.text == "" and reply.decision == "approve"
    with pytest.raises(ValidationError):
        AdminReply(kind="voice", sender="t:1")
    with pytest.raises(ValidationError):
        AdminReply(kind="button", decision="maybe", sender="t:1")
