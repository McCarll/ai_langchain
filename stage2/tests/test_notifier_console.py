from parking_admin.messages import compose_admin_message
from parking_admin.notifier import ConsoleNotifier
from tests.test_messages import _request


def test_console_records_and_prints_requests(out):
    console = ConsoleNotifier(out)
    receipt = console.send_request(compose_admin_message(_request()))
    assert receipt.channel == "console" and receipt.external_id == "7"
    assert console.sent[0].reservation_id == 7
    assert "[ADMIN CONSOLE]" in out.getvalue() and "request #7" in out.getvalue()


def test_console_texts_and_mark_decided(out):
    console = ConsoleNotifier(out)
    console.send_text("Reminder: #7")
    console.mark_decided(None, "Request #7 approved (rest).")
    assert console.texts == ["Reminder: #7", "Request #7 approved (rest)."]
    assert out.getvalue().count("[ADMIN CONSOLE]") == 2


def test_console_defaults_to_stdout(capsys):
    ConsoleNotifier().send_text("hello admin")
    assert "hello admin" in capsys.readouterr().out
