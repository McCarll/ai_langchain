"""How the exporter writes an entry: one interface, selected by ``MCP_EXPORT_MODE``.

* ``McpReservationWriter`` (``mcp``, default): official MCP client over streamable
  HTTP with a Bearer key -> ``record_confirmed_reservation`` on the MCP server;
* ``DirectFileWriter`` (``file``): calls the very same ``ReservationFileSink`` in
  process (same locks + journal, so it is safe next to a running server);
* ``FallbackWriter``: MCP first; after N consecutive transient failures of a row it is
  written directly (only when ``MCP_FALLBACK_TO_FILE=true`` and the admin process can
  reach the output directory).

Every failure is a ``WriteError`` with a generic ``code`` and ``permanent`` flag; the
texts never contain the key or customer data (tool error texts are not echoed).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import timedelta
from typing import Protocol

import anyio
import httpx
from parking_admin.sanitize import redact_secrets

from parking_mcp.config import McpSettings, require_mcp_key, warn_if_plain_http
from parking_mcp.models import PERMANENT_CODES, ErrorCode, ReservationEntry, WriteResult
from parking_mcp.sink import ReservationFileSink, SinkError

logger = logging.getLogger(__name__)

TOOL_NAME = "record_confirmed_reservation"  # the server's only tool (parking_mcp.server)
HttpClientFactory = Callable[
    [dict[str, str], float], AbstractAsyncContextManager[httpx.AsyncClient]
]
_TOOL_CODES = {code.value: code for code in ErrorCode}


class WriteError(RuntimeError):
    """``code``: generic reason; ``permanent``: a retry with the same data cannot help."""

    def __init__(self, code: ErrorCode, detail: str = "", *, permanent: bool | None = None):
        self.code = code
        self.permanent = code in PERMANENT_CODES if permanent is None else permanent
        super().__init__(f"{code.value}: {detail}" if detail else code.value)


class ReservationWriter(Protocol):
    name: str

    def write(self, entry: ReservationEntry) -> WriteResult: ...

    def check(self) -> bool: ...

    def close(self) -> None: ...


# ------------------------------------------------------------------------ MCP client
@asynccontextmanager
async def default_http_client(
    headers: dict[str, str], timeout: float
) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(headers=headers, timeout=timeout) as client:
        yield client


def _leaves(exc: BaseException) -> Iterable[BaseException]:
    """The exception itself, the members of exception groups and their causes."""
    stack, seen = [exc], set()
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if isinstance(current, BaseExceptionGroup):
            stack.extend(current.exceptions)
        for linked in (current.__cause__, current.__context__):
            if linked is not None:
                stack.append(linked)


#: HTTP status -> (code, permanent); 401/403 are transient on purpose: fixing a rotated
#: key must not lose data
_HTTP_ERRORS: dict[int, tuple[ErrorCode, bool]] = {
    401: (ErrorCode.UNAUTHORIZED, False),
    403: (ErrorCode.UNAUTHORIZED, False),
    429: (ErrorCode.RATE_LIMITED, False),
    413: (ErrorCode.INVALID_INPUT, True),
    400: (ErrorCode.PROTOCOL, False),
    404: (ErrorCode.PROTOCOL, False),
    405: (ErrorCode.PROTOCOL, False),
    421: (ErrorCode.PROTOCOL, False),
}


def _classify_leaf(leaf: BaseException) -> WriteError | None:
    if isinstance(leaf, WriteError):
        return leaf
    if isinstance(leaf, httpx.HTTPStatusError):
        status = leaf.response.status_code
        code, permanent = _HTTP_ERRORS.get(status, (ErrorCode.UNREACHABLE, False))
        return WriteError(code, f"HTTP {status}", permanent=permanent)
    if isinstance(leaf, httpx.TimeoutException | TimeoutError):
        return WriteError(ErrorCode.TIMEOUT)
    if isinstance(leaf, httpx.TransportError | ConnectionError | OSError):
        return WriteError(ErrorCode.UNREACHABLE, type(leaf).__name__)
    return None


def classify(exc: BaseException) -> WriteError:
    """Map transport/protocol failures to a ``WriteError`` (no texts copied)."""
    for leaf in _leaves(exc):
        error = _classify_leaf(leaf)
        if error is not None:
            return error
    return WriteError(ErrorCode.PROTOCOL, type(exc).__name__, permanent=False)


def _tool_error_code(text: str) -> ErrorCode:
    """The generic code at the end of a tool error text; anything else = invalid input
    (e.g. argument validation by the SDK, whose text echoes values: never logged)."""
    word = text.rsplit(":", 1)[-1].strip()
    return _TOOL_CODES.get(word, ErrorCode.INVALID_INPUT)


class McpReservationWriter:
    name = "mcp"

    def __init__(
        self,
        url: str,
        api_key: str,
        *,
        timeout_s: float = 10.0,
        http_client_factory: HttpClientFactory | None = None,
    ) -> None:
        self.url = url
        self.timeout_s = timeout_s
        self._api_key = api_key
        self._factory = http_client_factory or default_http_client
        #: ``tools/list`` was checked once (the server must expose exactly our tool)
        self._tools_verified = False

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    async def _session_call(self, entry: ReservationEntry | None) -> WriteResult | None:
        from mcp.client.session import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        async with (
            self._factory(self._headers(), self.timeout_s) as client,
            streamable_http_client(self.url, http_client=client) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            if not self._tools_verified or entry is None:
                names = sorted(t.name for t in (await session.list_tools()).tools)
                if names != [TOOL_NAME]:
                    raise WriteError(ErrorCode.PROTOCOL, "unexpected tool set", permanent=False)
                self._tools_verified = True
            if entry is None:
                return None
            result = await session.call_tool(
                TOOL_NAME,
                entry.tool_arguments(),
                read_timeout_seconds=timedelta(seconds=self.timeout_s),
            )
        if result.isError:
            text = " ".join(getattr(block, "text", "") for block in result.content)
            raise WriteError(_tool_error_code(text))
        try:
            return WriteResult.model_validate(result.structuredContent or {})
        except ValueError:
            raise WriteError(ErrorCode.PROTOCOL, "malformed tool result") from None

    async def _guarded(self, entry: ReservationEntry | None) -> WriteResult | None:
        try:
            with anyio.fail_after(self.timeout_s * 2):  # whole exchange, incl. handshake
                return await self._session_call(entry)
        except WriteError:
            raise
        except Exception as exc:
            raise classify(exc) from None

    def write(self, entry: ReservationEntry) -> WriteResult:
        result = anyio.run(self._guarded, entry)
        assert result is not None
        return result

    def check(self) -> bool:
        """Handshake + ``tools/list`` (used by ``parking-mcp check``); never raises."""
        try:
            anyio.run(self._guarded, None)
        except WriteError as exc:
            logger.warning("MCP server check failed: %s", self.redact(str(exc)))
            return False
        return True

    def redact(self, text: str) -> str:
        return redact_secrets(text, [self._api_key])

    def close(self) -> None:
        """Connections are per call (stateless server); nothing to release."""


# ---------------------------------------------------------------------- direct file
class DirectFileWriter:
    name = "file"

    def __init__(self, sink: ReservationFileSink) -> None:
        self.sink = sink

    def write(self, entry: ReservationEntry) -> WriteResult:
        from parking_mcp.formatting import FormatError

        try:
            outcome = self.sink.append(entry)
        except FormatError:
            raise WriteError(ErrorCode.INVALID_INPUT) from None
        except SinkError as exc:
            raise WriteError(exc.code) from None
        except OSError as exc:
            raise WriteError(ErrorCode.STORAGE, type(exc).__name__) from None
        return WriteResult(outcome=outcome, reservation_id=entry.reservation_id)

    def check(self) -> bool:
        try:
            self.sink.check()
        except SinkError:
            return False
        return True

    def close(self) -> None:
        self.sink.close()


# ------------------------------------------------------------------------- fallback
class FallbackWriter:
    """Primary (MCP) first; after ``after_failures`` transient failures of one row the
    secondary (direct file) is used for it. ``last_writer`` tells which one wrote."""

    name = "mcp+file"

    def __init__(
        self,
        primary: ReservationWriter,
        secondary: ReservationWriter,
        *,
        after_failures: int = 3,
    ) -> None:
        self.primary, self.secondary = primary, secondary
        self.after_failures = after_failures
        self._failures: dict[int, int] = {}
        self.last_writer = primary.name

    def write(self, entry: ReservationEntry) -> WriteResult:
        rid = entry.reservation_id
        if self._failures.get(rid, 0) < self.after_failures:
            try:
                result = self.primary.write(entry)
            except WriteError as exc:
                if exc.permanent:
                    raise
                self._failures[rid] = self._failures.get(rid, 0) + 1
                if self._failures[rid] < self.after_failures:
                    raise
                logger.warning(
                    "Reservation #%d: MCP server failed %d times (%s); writing it directly",
                    rid,
                    self._failures[rid],
                    exc.code.value,
                )
            else:
                self._failures.pop(rid, None)
                self.last_writer = self.primary.name
                return result
        result = self.secondary.write(entry)
        self._failures.pop(rid, None)
        self.last_writer = self.secondary.name
        return result

    def check(self) -> bool:
        return self.primary.check() or self.secondary.check()

    def close(self) -> None:
        self.primary.close()
        self.secondary.close()


def writer_name(writer: ReservationWriter) -> str:
    """Which path wrote the last entry (``mcp`` / ``file``)."""
    return getattr(writer, "last_writer", writer.name)


def create_writer(
    settings: McpSettings, *, http_client_factory: HttpClientFactory | None = None
) -> ReservationWriter | None:
    """The writer for ``MCP_EXPORT_MODE`` (``None`` for ``off``)."""
    from parking_mcp.server import sink_from_settings

    if settings.mcp_export_mode == "off":
        return None
    if settings.mcp_export_mode == "file":
        return DirectFileWriter(sink_from_settings(settings))
    warn_if_plain_http(settings)
    mcp_writer = McpReservationWriter(
        settings.mcp_server_url,
        require_mcp_key(settings).decode(),
        timeout_s=settings.mcp_client_timeout_s,
        http_client_factory=http_client_factory,
    )
    if not settings.mcp_fallback_to_file:
        return mcp_writer
    return FallbackWriter(
        mcp_writer,
        DirectFileWriter(sink_from_settings(settings)),
        after_failures=settings.mcp_fallback_after_attempts,
    )
