"""The MCP server over the real protocol (official client, in process, with auth)."""

from __future__ import annotations

import logging

import anyio
import httpx
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from parking_mcp.formatting import parse_line
from parking_mcp.server import TOOL_NAME, create_asgi_app, sink_from_settings
from tests.conftest import MCP_KEY, URL
from tests.helpers import EXAMPLE_LINE, entry


def session_run(settings, sink, work):
    """Run ``await work(session)`` against a fresh in-process server app."""
    server = create_asgi_app(settings, sink)

    async def main():
        async with (
            server.lifespan(),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.app),
                headers={"Authorization": f"Bearer {MCP_KEY}"},
            ) as client,
            streamable_http_client(URL, http_client=client) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            return await work(session)

    return anyio.run(main)


def call(settings, sink, *argument_sets):
    async def work(session):
        return [await session.call_tool(TOOL_NAME, args) for args in argument_sets]

    return session_run(settings, sink, work)


def text(result) -> str:
    return " ".join(getattr(block, "text", "") for block in result.content)


def test_exactly_one_tool_no_resources_no_prompts(settings, sink):
    async def work(session):
        tools = (await session.list_tools()).tools
        resources = (await session.list_resources()).resources
        prompts = (await session.list_prompts()).prompts
        return tools, resources, prompts

    tools, resources, prompts = session_run(settings, sink, work)
    assert [t.name for t in tools] == [TOOL_NAME]
    schema = tools[0].inputSchema
    assert sorted(schema["properties"]) == [
        "approved_at",
        "car_number",
        "name",
        "period_end",
        "period_start",
        "reservation_id",
    ]
    assert "path" not in str(schema).lower()
    assert tools[0].outputSchema is not None  # structured WriteResult
    assert resources == [] and prompts == []


def test_call_writes_one_line_and_repeat_is_duplicate(settings, sink, caplog):
    caplog.set_level(logging.INFO)
    first, second = call(settings, sink, entry().tool_arguments(), entry().tool_arguments())
    assert not first.isError
    assert first.structuredContent == {"ok": True, "outcome": "written", "reservation_id": 7}
    assert second.structuredContent["outcome"] == "duplicate"
    assert sink.lines() == [EXAMPLE_LINE]
    assert "John" not in caplog.text and "AB-123-CD" not in caplog.text  # never log data
    assert "Reservation #7 written" in caplog.text


def test_invalid_arguments_are_errors_and_write_nothing(settings, sink):
    base = entry().tool_arguments()
    results = call(
        settings,
        sink,
        {**base, "reservation_id": "seven"},
        {**base, "period_start": "2030-01-08T09:00:00"},  # naive
        {**base, "name": ""},
        {**base, "period_end": base["period_start"]},
        {**base, "reservation_id": 0},
        {k: v for k, v in base.items() if k != "car_number"},
    )
    assert all(r.isError for r in results)
    assert sink.lines() == []


def test_own_error_texts_carry_only_a_code(settings, sink):
    secret_name = "Very Secret Person"
    (result,) = call(
        settings,
        sink,
        {**entry(name=secret_name).tool_arguments(), "period_start": "2030-01-08T09:00:00"},
    )
    assert result.isError and text(result).endswith("invalid_input")
    assert secret_name not in text(result)


def test_unknown_tool_is_refused(settings, sink):
    async def work(session):
        return await session.call_tool("read_file", {"path": "/etc/passwd"})

    result = session_run(settings, sink, work)
    assert result.isError and "Unknown tool" in text(result)


def test_conflicting_content_for_same_id(settings, sink):
    _, conflict = call(
        settings, sink, entry().tool_arguments(), entry(name="Other Name").tool_arguments()
    )
    assert conflict.isError and text(conflict).endswith("conflict")
    assert sink.lines() == [EXAMPLE_LINE]


def test_injection_payload_stays_one_escaped_line(settings, sink):
    payload = "Eve | X\nMallory | ZZ-999 | 2030-01-01 00:00 - 2030-01-01 01:00 | forged"
    (result,) = call(settings, sink, entry(name=payload).tool_arguments())
    assert not result.isError
    (line,) = sink.lines()
    fields = parse_line(line)
    assert len(fields) == 4 and fields[1] == "AB-123-CD"
    assert fields[0].startswith("Eve | X Mallory | ZZ-999")


def test_long_name_is_truncated(settings, sink):
    (result,) = call(settings, sink, entry(name="N" * 200).tool_arguments())
    assert not result.isError
    assert len(parse_line(sink.lines()[0])[0]) == 100


def test_storage_errors_map_to_codes(settings, sink, monkeypatch):
    def boom(_entry):
        raise RuntimeError("John Smith internal detail")

    monkeypatch.setattr(sink, "append", boom)
    (result,) = call(settings, sink, entry().tool_arguments())
    assert result.isError and text(result).endswith("internal")
    assert "John" not in text(result)


def test_health_degraded_when_directory_unwritable(settings):
    sink = sink_from_settings(settings)
    sink.append(entry())
    sink.path.parent.chmod(0o500)
    try:
        server = create_asgi_app(settings, sink)

        async def main():
            async with (
                server.lifespan(),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=server.app),
                    base_url="http://127.0.0.1:8765",
                ) as client,
            ):
                return await client.get("/health")

        response = anyio.run(main)
    finally:
        sink.path.parent.chmod(0o700)
    assert response.status_code == 503
    assert response.json() == {"status": "degraded", "version": "0.1.0"}  # no reason in public


def health_responses(settings, sink, count, *, clock=None):
    kwargs = {"clock": clock} if clock is not None else {}
    server = create_asgi_app(settings, sink, **kwargs)

    async def main():
        async with (
            server.lifespan(),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.app), base_url="http://127.0.0.1:8765"
            ) as client,
        ):
            results = []

            async def one():
                results.append(await client.get("/health"))

            async with anyio.create_task_group() as group:
                for _ in range(count):
                    group.start_soon(one)
            return results

    return anyio.run(main)


def test_health_is_cached_and_takes_no_lock_per_request(settings, sink, monkeypatch):
    """Review m1: a /health flood runs the file check once per cache period."""
    calls = []
    real = sink.check
    monkeypatch.setattr(sink, "check", lambda: calls.append(1) or real())
    now = [100.0]
    responses = health_responses(settings, sink, 50, clock=lambda: now[0])
    assert {r.status_code for r in responses} == {200}
    assert len(calls) == 1


def test_health_cache_refreshes_after_its_period(settings, sink, monkeypatch):
    from parking_mcp.server import HealthProbe
    from parking_mcp.sink import IntegrityError

    state = {"fail": False}

    def check():
        if state["fail"]:
            raise IntegrityError("x")

    now = [0.0]
    probe = HealthProbe(check, ttl_s=5, clock=lambda: now[0])

    async def main():
        first = await probe.status()
        state["fail"] = True
        cached = await probe.status()
        now[0] = 6
        return first, cached, await probe.status()

    assert anyio.run(main) == (None, None, "integrity")


def test_out_of_range_id_and_storage_oserror(settings, sink, monkeypatch):
    """Review m6: ids are capped; an OSError of the sink is a storage error."""
    (huge,) = call(settings, sink, {**entry().tool_arguments(), "reservation_id": 2**70})
    assert huge.isError and sink.lines() == []

    def disk_gone(_entry):
        raise OSError("disk")

    monkeypatch.setattr(sink, "append", disk_gone)
    (result,) = call(settings, sink, entry().tool_arguments())
    assert result.isError and text(result).endswith("storage")
