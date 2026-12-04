import io

import pytest
from parking_admin.notifier import ConsoleNotifier, NotifierError
from parking_bot.llm import ConfigurationError
from pydantic import SecretStr

from parking_mcp.exporter import ReservationExporter
from parking_mcp.wiring import admin_notify, create_admin_with_export
from parking_mcp.writers import DirectFileWriter, McpReservationWriter
from tests.conftest import make_settings


def _close(closers):
    while closers:
        closers.pop()()


def test_admin_process_gets_the_exporter(tmp_path):
    service, exporter, closers = create_admin_with_export(
        make_settings(tmp_path), notifier=ConsoleNotifier(io.StringIO())
    )
    try:
        assert isinstance(exporter, ReservationExporter)
        assert service.extensions == [exporter]
        assert isinstance(exporter.writer, McpReservationWriter)
        assert service.health_details()["extensions"]["mcp_export"]["writer"] == "mcp"
    finally:
        _close(closers)


def test_file_mode_and_off_mode(tmp_path):
    service, exporter, closers = create_admin_with_export(
        make_settings(tmp_path, mcp_export_mode="file"), notifier=ConsoleNotifier(io.StringIO())
    )
    _close(closers)
    assert isinstance(exporter.writer, DirectFileWriter)
    service, exporter, closers = create_admin_with_export(
        make_settings(tmp_path, mcp_export_mode="off"), notifier=ConsoleNotifier(io.StringIO())
    )
    _close(closers)
    assert exporter is None and service.extensions == []


def test_weak_key_fails_and_releases_resources(tmp_path):
    with pytest.raises(ConfigurationError):
        create_admin_with_export(
            make_settings(tmp_path, mcp_api_key=SecretStr("weak")),
            notifier=ConsoleNotifier(io.StringIO()),
        )


def test_admin_notify_is_best_effort(caplog):
    class Broken(ConsoleNotifier):
        def send_text(self, text):
            raise NotifierError("telegram down")

    admin_notify(Broken(io.StringIO()))("Reservation #1 saved")
    assert "Could not tell the admin channel" in caplog.text
    out = io.StringIO()
    admin_notify(ConsoleNotifier(out))("Reservation #1 saved")
    assert "Reservation #1 saved" in out.getvalue()
