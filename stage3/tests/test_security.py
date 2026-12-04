"""HTTP-level security of the MCP server (real middleware chain + real FastMCP app)."""

from __future__ import annotations

import hmac
from pathlib import Path

import anyio
import httpx
import pytest
from pydantic import SecretStr

from parking_mcp import security
from parking_mcp.security import BearerAuthMiddleware, TokenBucket, build_transport_security
from parking_mcp.server import create_asgi_app
from tests.conftest import MCP_KEY, make_settings

INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}
ACCEPT = {"Accept": "application/json, text/event-stream"}
AUTH = {"Authorization": f"Bearer {MCP_KEY}", **ACCEPT}


class FakeMonotonic:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def run_requests(settings, sink, requests, *, clock=None):
    """Send (method, path, kwargs) requests through the secured app; returns responses."""
    kwargs = {"clock": clock} if clock is not None else {}
    server = create_asgi_app(settings, sink, **kwargs)

    async def main():
        async with (
            server.lifespan(),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.app), base_url="http://127.0.0.1:8765"
            ) as client,
        ):
            return [await client.request(m, p, **kw) for m, p, kw in requests]

    return anyio.run(main)


def post(headers=None, **kw):
    return ("POST", "/mcp", {"json": INIT, "headers": headers or {}, **kw})


@pytest.mark.parametrize(
    "headers",
    [
        ACCEPT,
        {"Authorization": "Bearer wrong-key-" + "w" * 30, **ACCEPT},
        {"Authorization": f"Basic {MCP_KEY}", **ACCEPT},
        {"Authorization": f"bearer{MCP_KEY}", **ACCEPT},
        {"Authorization": "Bearer ", **ACCEPT},
    ],
)
def test_missing_or_invalid_token_gets_401_without_detail(settings, sink, headers, caplog):
    (response,) = run_requests(settings, sink, [post(headers)])
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {"error": "unauthorized"}
    assert sink.lines() == []
    assert MCP_KEY not in caplog.text and "wrong-key" not in caplog.text


def test_correct_and_previous_key_pass(tmp_path, sink):
    previous = "previous-key-" + "p" * 30
    settings = make_settings(tmp_path, mcp_api_key_previous=SecretStr(previous))
    responses = run_requests(
        settings,
        sink,
        [post(AUTH), post({"Authorization": f"Bearer {previous}", **ACCEPT})],
    )
    assert [r.status_code for r in responses] == [200, 200]
    assert responses[0].json()["result"]["serverInfo"]["name"] == "citypark-reservations"


def test_constant_time_comparison_is_used(settings, sink, monkeypatch):
    calls = []
    real = hmac.compare_digest

    def spy(a, b):
        calls.append((len(a), len(b)))
        return real(a, b)

    monkeypatch.setattr(security.hmac, "compare_digest", spy)
    run_requests(settings, sink, [post({"Authorization": "Bearer x", **ACCEPT})])
    assert calls and all(a == b == 32 for a, b in calls)  # digests: length never leaks


def test_bad_host_and_origin_refused(settings, sink):
    responses = run_requests(
        settings,
        sink,
        [
            post({**AUTH, "Host": "evil.example"}),
            post({**AUTH, "Origin": "http://evil.example"}),
            post({**AUTH, "Origin": "http://127.0.0.1:8765"}),  # not allowed either by default
            post({**AUTH, "Host": "localhost:8765"}),
        ],
    )
    assert [r.status_code for r in responses] == [421, 403, 403, 200]


def test_configured_host_and_origin_allowed(tmp_path, sink):
    settings = make_settings(
        tmp_path,
        mcp_allowed_hosts=["mcp-server:8765"],
        mcp_allowed_origins=["http://console.local:*"],
    )
    responses = run_requests(
        settings,
        sink,
        [
            post({**AUTH, "Host": "mcp-server:8765"}),
            post({**AUTH, "Origin": "http://console.local:3000"}),
        ],
    )
    assert [r.status_code for r in responses] == [200, 200]
    sdk = build_transport_security(settings)
    assert sdk.enable_dns_rebinding_protection and "mcp-server:8765" in sdk.allowed_hosts


def test_oversize_body_refused(settings, sink):
    big = b"{" + b" " * settings.mcp_max_body_bytes + b"}"

    async def chunks():
        for _ in range(4):
            yield b" " * (settings.mcp_max_body_bytes // 2)

    responses = run_requests(
        settings,
        sink,
        [
            ("POST", "/mcp", {"content": big, "headers": AUTH}),
            ("POST", "/mcp", {"content": chunks(), "headers": AUTH}),  # chunked, no length
            ("POST", "/mcp", {"content": b"{}", "headers": {**AUTH, "Content-Length": "abc"}}),
        ],
    )
    assert [r.status_code for r in responses] == [413, 413, 413]


def test_only_post_mcp_and_get_health(settings, sink):
    responses = run_requests(
        settings,
        sink,
        [
            ("GET", "/mcp", {"headers": AUTH}),
            ("DELETE", "/mcp", {"headers": AUTH}),
            ("POST", "/health", {}),
            ("GET", "/nothing", {"headers": AUTH}),
        ],
    )
    assert [r.status_code for r in responses] == [405, 405, 405, 404]
    assert responses[0].headers["allow"] == "POST"


def test_health_is_public_and_minimal(settings, sink):
    (response,) = run_requests(settings, sink, [("GET", "/health", {})])
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "0.1.0"}


def test_global_rate_limit_and_refill(tmp_path, sink):
    clock = FakeMonotonic()
    settings = make_settings(tmp_path, mcp_rate_limit_per_min=3)
    responses = run_requests(settings, sink, [post(AUTH)] * 4, clock=clock)
    assert [r.status_code for r in responses] == [200, 200, 200, 429]
    assert int(responses[-1].headers["retry-after"]) >= 1
    bucket = TokenBucket(3, clock=clock)
    for _ in range(3):
        assert bucket.take()
    assert not bucket.take()
    clock.now += 20  # 3/min -> one token after 20 s
    assert bucket.take()


def test_failed_auth_is_throttled_per_client(tmp_path, sink):
    clock = FakeMonotonic()
    settings = make_settings(tmp_path, mcp_auth_fail_per_min=2)
    bad = post({"Authorization": "Bearer nope", **ACCEPT})
    responses = run_requests(settings, sink, [bad, bad, bad, post(AUTH), bad], clock=clock)
    # wrong keys are braked per client; the right key from the same address still passes
    assert [r.status_code for r in responses] == [401, 401, 429, 200, 429]
    assert int(responses[2].headers["retry-after"]) >= 1


def test_valid_key_never_locked_out_by_failures_from_a_shared_address(tmp_path, sink):
    """Review M3: behind a proxy/NAT, an attacker's bad keys must not lock out the admin."""
    settings = make_settings(tmp_path, mcp_auth_fail_per_min=10)
    bad = post({"Authorization": "Bearer nope", **ACCEPT})
    responses = run_requests(settings, sink, [bad] * 12 + [post(AUTH)], clock=FakeMonotonic())
    assert responses[-2].status_code == 429 and responses[-1].status_code == 200


def test_unauthenticated_body_is_never_read(tmp_path):
    """Review m2: auth (headers only) runs before the body is buffered."""
    settings = make_settings(tmp_path)
    received = []

    async def app(scope, receive, send):  # pragma: no cover - must not be reached
        raise AssertionError("inner app reached")

    chain = security.wrap(app, settings, [MCP_KEY.encode()])
    sent = []

    async def receive():
        received.append(1)
        return {"type": "http.request", "body": b"x" * 100_000, "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [(b"host", b"127.0.0.1:8765"), (b"content-length", b"100000")],
        "client": ("10.0.0.9", 1234),
    }
    anyio.run(chain, scope, receive, send)
    assert sent[0]["status"] == 401 and received == []


def test_host_wildcard_only_matches_a_port():
    hosts = security.allowed_hosts(make_settings(Path("/tmp")))
    assert security._matches("127.0.0.1:8765", hosts)
    assert not security._matches("127.0.0.1:8765@evil.example", hosts)
    assert not security._matches("127.0.0.1:", hosts)
    assert len(hosts) == len(set(hosts))


def test_failure_buckets_are_bounded(monkeypatch):
    monkeypatch.setattr(security, "MAX_TRACKED_CLIENTS", 3)
    auth = BearerAuthMiddleware(lambda *_: None, [b"k" * 32])
    for client in ("a", "b", "c", "d", "e"):
        auth._bucket(client)
    assert list(auth._failures) == ["c", "d", "e"]
    with pytest.raises(ValueError, match="key"):
        BearerAuthMiddleware(lambda *_: None, [])


def test_non_http_scopes_pass_through():
    seen = []

    async def app(scope, receive, send):
        seen.append(scope["type"])

    async def main():
        for layer in (
            security.HostOriginGuard(app, [], []),
            security.MethodGuard(app),
            security.BodyLimitMiddleware(app, 10),
            security.RateLimitMiddleware(app, 1),
            BearerAuthMiddleware(app, [b"k" * 32]),
        ):
            await layer({"type": "lifespan"}, None, None)

    anyio.run(main)
    assert seen == ["lifespan"] * 5
