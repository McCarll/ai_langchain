"""Pure-ASGI security layers in front of the MCP app (outermost first).

``HostOriginGuard`` (DNS rebinding: Host/Origin allow-lists) -> ``MethodGuard`` (only
``POST /mcp``: no SSE streams, no sessions) -> ``BearerAuthMiddleware``
(``Authorization: Bearer <key>``, constant-time; headers only, so nothing of the body
is read before the caller is authenticated; failed attempts throttled per client: 401,
then 429 - a valid key always passes) -> ``RateLimitMiddleware`` (global token bucket
for authenticated calls, 429) -> ``BodyLimitMiddleware`` (413). ``/health`` is exempt
from auth and from the rate limit; it only reveals the status and the version and is
served from a cached check (``server.HealthProbe``).

Nothing here logs header values or bodies: rejected requests are logged with the
reason and the client address only.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable

from mcp.server.transport_security import TransportSecuritySettings
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from parking_mcp.config import McpSettings

logger = logging.getLogger(__name__)

MCP_PATH = "/mcp"
HEALTH_PATH = "/health"
PUBLIC_PATHS = frozenset({HEALTH_PATH})
MAX_TRACKED_CLIENTS = 1024
Clock = Callable[[], float]


async def send_json(
    send: Send, status: int, body: dict, headers: Iterable[tuple[bytes, bytes]] = ()
) -> None:
    payload = json.dumps(body).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode()),
                *headers,
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload})


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", ()):
        if key.lower() == name:
            return value.decode("latin-1")
    return None


def _client(scope: Scope) -> str:
    client = scope.get("client")
    return str(client[0]) if client else "unknown"


def _matches(value: str, patterns: Iterable[str]) -> bool:
    """Exact match, or ``prefix:*`` = that prefix followed by a port number only."""
    for pattern in patterns:
        if value == pattern:
            return True
        if pattern.endswith(":*"):
            prefix = pattern[:-1]
            port = value[len(prefix) :]
            if value.startswith(prefix) and port.isascii() and port.isdigit():
                return True
    return False


def allowed_hosts(settings: McpSettings) -> list[str]:
    loopback = ["127.0.0.1", "localhost", "[::1]"]
    hosts = [f"{h}:*" for h in loopback] + loopback
    return hosts + [h for h in settings.mcp_allowed_hosts if h not in hosts]


def build_transport_security(settings: McpSettings) -> TransportSecuritySettings:
    """Explicit SDK settings (never the SDK's auto-default: docker binds 0.0.0.0)."""
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts(settings),
        allowed_origins=list(settings.mcp_allowed_origins),
    )


class HostOriginGuard:
    def __init__(self, app: ASGIApp, hosts: list[str], origins: list[str]) -> None:
        self.app, self.hosts, self.origins = app, hosts, origins

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            host = _header(scope, b"host")
            if not host or not _matches(host, self.hosts):
                logger.warning("Refused a request with an unexpected Host from %s", _client(scope))
                await send_json(send, 421, {"error": "invalid host"})
                return
            origin = _header(scope, b"origin")
            if origin is not None and not _matches(origin, self.origins):
                logger.warning("Refused a cross-origin request from %s", _client(scope))
                await send_json(send, 403, {"error": "origin not allowed"})
                return
        await self.app(scope, receive, send)


class MethodGuard:
    """Only ``POST /mcp`` (stateless JSON) and ``GET /health`` are served."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path, method = scope.get("path", ""), scope.get("method", "")
            if path == MCP_PATH and method != "POST":
                await send_json(send, 405, {"error": "method not allowed"}, [(b"allow", b"POST")])
                return
            if path == HEALTH_PATH and method != "GET":
                await send_json(send, 405, {"error": "method not allowed"}, [(b"allow", b"GET")])
                return
        await self.app(scope, receive, send)


class BodyLimitMiddleware:
    """Buffers at most ``max_bytes`` of the body (Content-Length or chunked) -> 413."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return
        declared = _header(scope, b"content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > self.max_bytes):
            await send_json(send, 413, {"error": "request body too large"})
            return
        chunks: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":  # client went away
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > self.max_bytes:
                await send_json(send, 413, {"error": "request body too large"})
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": b"".join(chunks), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


class TokenBucket:
    """``rate_per_min`` tokens per minute, burst = ``capacity`` (default: one minute)."""

    def __init__(
        self, rate_per_min: int, *, capacity: int | None = None, clock: Clock = time.monotonic
    ) -> None:
        self.rate = rate_per_min / 60.0
        self.capacity = float(capacity if capacity is not None else rate_per_min)
        self.clock = clock
        self.tokens = self.capacity
        self.updated = clock()
        self._lock = threading.Lock()

    def _refill(self) -> None:
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now

    def take(self) -> bool:
        with self._lock:
            self._refill()
            if self.tokens >= 1:
                self.tokens -= 1
                return True
            return False

    def retry_after(self) -> int:
        with self._lock:
            self._refill()
            return max(1, math.ceil((1 - self.tokens) / self.rate))


class RateLimitMiddleware:
    def __init__(self, app: ASGIApp, per_min: int, *, clock: Clock = time.monotonic) -> None:
        self.app = app
        self.bucket = TokenBucket(per_min, clock=clock)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        limited = scope["type"] == "http" and scope.get("path") not in PUBLIC_PATHS
        if limited and not self.bucket.take():
            retry = str(self.bucket.retry_after()).encode()
            logger.warning("Rate limit exceeded (client %s)", _client(scope))
            await send_json(send, 429, {"error": "rate limited"}, [(b"retry-after", retry)])
            return
        await self.app(scope, receive, send)


def _digest(value: bytes) -> bytes:
    return hashlib.sha256(value).digest()


class BearerAuthMiddleware:
    """``Authorization: Bearer <key>``; failed attempts are throttled per client address.

    The key is checked first: a valid key always passes and never touches the failure
    bucket, so bad requests from a shared address (NAT, reverse proxy) cannot lock the
    admin service out. Wrong keys use up the client's bucket (401) and then get 429.
    Brute force is prevented by the key length (>= 32 random characters, checked at
    start-up), the bucket limits the cost and the log noise of failed attempts.
    """

    def __init__(
        self,
        app: ASGIApp,
        keys: list[bytes],
        *,
        fail_per_min: int = 10,
        exempt: frozenset[str] = PUBLIC_PATHS,
        clock: Clock = time.monotonic,
    ) -> None:
        if not keys:
            raise ValueError("at least one key is required")
        self.app = app
        self._digests = [_digest(k) for k in keys]
        self.exempt = exempt
        self.fail_per_min = fail_per_min
        self.clock = clock
        self._failures: OrderedDict[str, TokenBucket] = OrderedDict()
        self._lock = threading.Lock()

    def _bucket(self, client: str) -> TokenBucket:
        with self._lock:
            bucket = self._failures.pop(client, None)
            if bucket is None:
                bucket = TokenBucket(self.fail_per_min, clock=self.clock)
            self._failures[client] = bucket
            while len(self._failures) > MAX_TRACKED_CLIENTS:
                self._failures.popitem(last=False)
            return bucket

    def authorized(self, header: str | None) -> bool:
        if not header:
            return False
        scheme, _, token = header.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            return False
        candidate = _digest(token.strip().encode())
        # Compare against every key (no early exit) in constant time per key.
        matches = [hmac.compare_digest(candidate, digest) for digest in self._digests]
        return any(matches)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") in self.exempt:
            await self.app(scope, receive, send)
            return
        if self.authorized(_header(scope, b"authorization")):
            await self.app(scope, receive, send)
            return
        client = _client(scope)
        bucket = self._bucket(client)
        if not bucket.take():
            retry = str(bucket.retry_after()).encode()
            logger.warning("Too many failed authentications from %s", client)
            await send_json(send, 429, {"error": "rate limited"}, [(b"retry-after", retry)])
            return
        logger.warning("Rejected an unauthenticated request from %s", client)
        await send_json(send, 401, {"error": "unauthorized"}, [(b"www-authenticate", b"Bearer")])


def wrap(
    app: ASGIApp, settings: McpSettings, keys: list[bytes], *, clock: Clock = time.monotonic
) -> ASGIApp:
    """The full chain around the MCP app (see the module docstring for the order)."""
    # Auth needs only the headers, so it runs before any body is buffered. The global
    # bucket sits *behind* auth: unauthenticated floods are throttled per client by the
    # failed-auth bucket and cannot use up the admin service's budget; a rate-limited
    # call is refused before its body is read.
    secured: ASGIApp = BodyLimitMiddleware(app, settings.mcp_max_body_bytes)
    secured = RateLimitMiddleware(secured, settings.mcp_rate_limit_per_min, clock=clock)
    secured = BearerAuthMiddleware(
        secured, keys, fail_per_min=settings.mcp_auth_fail_per_min, clock=clock
    )
    secured = MethodGuard(secured)
    return HostOriginGuard(secured, allowed_hosts(settings), list(settings.mcp_allowed_origins))
