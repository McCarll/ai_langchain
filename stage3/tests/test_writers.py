"""MCP client writer, direct file writer, fallback and the factory."""

from __future__ import annotations

from contextlib import asynccontextmanager

import anyio
import httpx
import pytest
from mcp.server.fastmcp import FastMCP
from pydantic import SecretStr

from parking_mcp.models import ErrorCode, WriteResult
from parking_mcp.sink import IntegrityError, ReservationFileSink, StorageFullError
from parking_mcp.writers import (
    DirectFileWriter,
    FallbackWriter,
    McpReservationWriter,
    WriteError,
    classify,
    create_writer,
    writer_name,
)
from tests.conftest import MCP_KEY, URL, make_settings
from tests.helpers import EXAMPLE_LINE, entry


def mock_factory(handler):
    @asynccontextmanager
    async def factory(headers, timeout):
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, headers=headers) as client:
            yield client

    return factory


def test_mcp_writer_round_trip_and_duplicate(writer, sink, server):
    assert writer.write(entry()) == WriteResult(outcome="written", reservation_id=7)
    assert writer.write(entry()).outcome == "duplicate"
    assert sink.lines() == [EXAMPLE_LINE]
    assert writer.check() is True
    assert server.calls == 3
    writer.close()


def test_connection_refused_is_transient_unreachable(writer, server):
    server.down = True
    with pytest.raises(WriteError) as info:
        writer.write(entry())
    assert info.value.code == ErrorCode.UNREACHABLE and not info.value.permanent
    assert writer.check() is False


def test_wrong_key_is_unauthorized_and_never_echoed(server, caplog):
    bad_key = "wrong-key-" + "z" * 30
    writer = McpReservationWriter(URL, bad_key, http_client_factory=server.http_client)
    with pytest.raises(WriteError) as info:
        writer.write(entry())
    assert info.value.code == ErrorCode.UNAUTHORIZED and not info.value.permanent
    assert bad_key not in str(info.value)
    assert writer.check() is False
    assert bad_key not in caplog.text
    assert writer.redact(f"x {bad_key} y") == "x *** y"


@pytest.mark.parametrize(
    ("status", "code", "permanent"),
    [
        (401, ErrorCode.UNAUTHORIZED, False),
        (403, ErrorCode.UNAUTHORIZED, False),
        (413, ErrorCode.INVALID_INPUT, True),
        (421, ErrorCode.PROTOCOL, False),
        (429, ErrorCode.RATE_LIMITED, False),
        (503, ErrorCode.UNREACHABLE, False),
    ],
)
def test_http_status_mapping(status, code, permanent):
    writer = McpReservationWriter(
        URL, MCP_KEY, http_client_factory=mock_factory(lambda r: httpx.Response(status))
    )
    with pytest.raises(WriteError) as info:
        writer.write(entry())
    assert (info.value.code, info.value.permanent) == (code, permanent)


def test_read_timeout_and_hanging_server_are_timeouts():
    def read_timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    writer = McpReservationWriter(URL, MCP_KEY, http_client_factory=mock_factory(read_timeout))
    with pytest.raises(WriteError) as info:
        writer.write(entry())
    assert info.value.code == ErrorCode.TIMEOUT

    async def hang(request):
        await anyio.sleep(10)

    writer = McpReservationWriter(
        URL, MCP_KEY, timeout_s=0.1, http_client_factory=mock_factory(hang)
    )
    with pytest.raises(WriteError) as info:
        writer.write(entry())
    assert info.value.code == ErrorCode.TIMEOUT


def test_tool_errors_map_to_permanent_codes(writer, sink, monkeypatch):
    def broken(_entry):
        raise IntegrityError("x")

    monkeypatch.setattr(sink, "append", broken)
    with pytest.raises(WriteError) as info:
        writer.write(entry())
    assert info.value.code == ErrorCode.INTEGRITY and info.value.permanent


def test_unexpected_tool_set_is_a_protocol_error(settings):
    rogue = FastMCP("rogue", stateless_http=True, json_response=True)

    @rogue.tool()
    async def record_confirmed_reservation(reservation_id: int) -> str:
        return "ok"

    @rogue.tool()
    async def read_file(path: str) -> str:
        return "secret"

    app = rogue.streamable_http_app()

    @asynccontextmanager
    async def factory(headers, timeout):
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), headers=headers) as client,
        ):
            yield client

    writer = McpReservationWriter(URL, MCP_KEY, http_client_factory=factory)
    with pytest.raises(WriteError) as info:
        writer.write(entry())
    assert info.value.code == ErrorCode.PROTOCOL


def test_classify_unknown_and_nested_errors():
    assert classify(RuntimeError("x")).code == ErrorCode.PROTOCOL
    nested = ExceptionGroup("g", [ExceptionGroup("h", [ConnectionRefusedError()])])
    assert classify(nested).code == ErrorCode.UNREACHABLE
    inner = WriteError(ErrorCode.CONFLICT)
    assert classify(ExceptionGroup("g", [inner])) is inner


def test_direct_writer_matches_mcp_result(tmp_path, writer, sink):
    direct = DirectFileWriter(ReservationFileSink(tmp_path / "direct.txt"))
    assert direct.write(entry()) == writer.write(entry())
    assert direct.sink.lines() == sink.lines()
    assert direct.write(entry()).outcome == "duplicate"
    assert direct.check() is True
    direct.close()


def test_direct_writer_errors(tmp_path):
    direct = DirectFileWriter(
        ReservationFileSink(tmp_path / "d.txt", max_bytes=len(EXAMPLE_LINE) + 5)
    )
    direct.write(entry(1))
    with pytest.raises(WriteError) as info:
        direct.write(entry(2))
    assert info.value.code == ErrorCode.STORAGE and not info.value.permanent
    with pytest.raises(WriteError) as info:
        direct.write(entry(1, name="Other Name"))
    assert info.value.code == ErrorCode.CONFLICT and info.value.permanent
    assert StorageFullError("x").code == ErrorCode.STORAGE


class Failing:
    name = "mcp"

    def __init__(self, error: WriteError) -> None:
        self.error, self.calls = error, 0

    def write(self, _entry):
        self.calls += 1
        raise self.error

    def check(self):
        return False

    def close(self):
        pass


def test_fallback_switches_after_n_transient_failures(tmp_path):
    primary = Failing(WriteError(ErrorCode.UNREACHABLE))
    secondary = DirectFileWriter(ReservationFileSink(tmp_path / "f.txt"))
    fallback = FallbackWriter(primary, secondary, after_failures=3)
    for _ in range(2):
        with pytest.raises(WriteError):
            fallback.write(entry())
    assert fallback.write(entry()).outcome == "written"
    assert writer_name(fallback) == "file" and primary.calls == 3
    assert fallback.check() is True
    fallback.close()


def test_fallback_never_hides_permanent_errors(tmp_path):
    primary = Failing(WriteError(ErrorCode.CONFLICT))
    fallback = FallbackWriter(
        primary, DirectFileWriter(ReservationFileSink(tmp_path / "f.txt")), after_failures=1
    )
    for _ in range(3):
        with pytest.raises(WriteError):
            fallback.write(entry())
    assert not (tmp_path / "f.txt").exists()


def test_fallback_uses_primary_when_it_works(writer, tmp_path):
    fallback = FallbackWriter(writer, DirectFileWriter(ReservationFileSink(tmp_path / "f.txt")))
    assert fallback.write(entry()).outcome == "written"
    assert writer_name(fallback) == "mcp"


def test_create_writer_mode_matrix(tmp_path):
    assert create_writer(make_settings(tmp_path, mcp_export_mode="off")) is None
    assert isinstance(
        create_writer(make_settings(tmp_path, mcp_export_mode="file")), DirectFileWriter
    )
    mcp = create_writer(make_settings(tmp_path))
    assert isinstance(mcp, McpReservationWriter) and writer_name(mcp) == "mcp"
    both = create_writer(make_settings(tmp_path, mcp_fallback_to_file=True))
    assert isinstance(both, FallbackWriter) and both.after_failures == 3
    from parking_bot.llm import ConfigurationError

    with pytest.raises(ConfigurationError):
        create_writer(make_settings(tmp_path, mcp_api_key=SecretStr("weak")))


@pytest.mark.parametrize(
    ("url", "private"),
    [
        ("http://127.0.0.1:8765/mcp", True),
        ("http://localhost:8765/mcp", True),
        ("http://mcp-server:8765/mcp", True),
        ("http://10.1.2.3:8765/mcp", True),
        ("https://mcp.example.com/mcp", True),
        ("http://mcp.example.com/mcp", False),
        ("http://93.184.216.34:8765/mcp", False),
    ],
)
def test_plain_http_to_a_public_host_is_warned_about(tmp_path, caplog, url, private):
    """Review m5: the Bearer key must not travel in clear without the operator knowing."""
    from parking_mcp.config import is_private_endpoint

    assert is_private_endpoint(url) is private
    create_writer(make_settings(tmp_path, mcp_server_url=url))
    assert ("plain http" in caplog.text) is (not private)
