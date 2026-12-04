"""The MCP server: one tool, ``record_confirmed_reservation``, writing to a fixed file.

Official MCP Python SDK (``FastMCP``), streamable HTTP, stateless, JSON responses
(no sessions, no SSE streams). The tool takes *structured* fields; the server cleans,
escapes and formats the line itself and appends it through ``ReservationFileSink``
(idempotent by reservation id + approval time). There is no path argument, no read tool, no
resources and no prompts (least privilege). Tool errors carry a generic code only
(``invalid_input``, ``conflict``, ``integrity``, ``storage``, ``busy``, ``internal``);
nothing of the arguments is logged.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, cast

import anyio.to_thread
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp

from parking_mcp import __version__
from parking_mcp.config import McpSettings, accepted_keys, check_server_settings
from parking_mcp.formatting import FormatError
from parking_mcp.models import (
    MAX_NAME_INPUT,
    MAX_PLATE_INPUT,
    MAX_RESERVATION_ID,
    ErrorCode,
    ReservationEntry,
    WriteResult,
)
from parking_mcp.security import build_transport_security, wrap
from parking_mcp.sink import ReservationFileSink, SinkError

logger = logging.getLogger(__name__)

HEALTH_TTL_S = 5.0
SERVER_NAME = "citypark-reservations"
TOOL_NAME = "record_confirmed_reservation"
TOOL_DESCRIPTION = (
    "Append one administrator-approved parking reservation to the reservations file "
    "(Name | Car Number | Reservation Period | Approval Time). Idempotent by "
    "reservation_id: a repeated call returns outcome 'duplicate' and writes nothing."
)
INSTRUCTIONS = (
    "Records approved CityPark Central reservations. Call record_confirmed_reservation "
    "only after a human administrator approved the reservation."
)


def sink_from_settings(settings: McpSettings) -> ReservationFileSink:
    return ReservationFileSink(
        settings.output_path,
        mode=settings.file_mode,
        max_bytes=settings.mcp_max_file_bytes,
        lock_timeout_s=settings.mcp_lock_timeout_s,
        header=settings.mcp_file_header,
    )


class HealthProbe:
    """Cached result of ``sink.check`` for the public ``/health`` route.

    The check takes the file lock and reads the journal, so it runs at most once per
    ``ttl_s`` (one refresh at a time; concurrent callers wait for it and share the
    result): a flood of unauthenticated ``/health`` requests cannot compete with
    writes for the lock or the worker threads. Changes are logged with the reason,
    which the public response does not reveal.
    """

    def __init__(
        self,
        check: Callable[[], None],
        *,
        ttl_s: float = HEALTH_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.check, self.ttl_s, self.clock = check, ttl_s, clock
        self._checked_at: float | None = None
        self._reason: str | None = None
        self._lock: anyio.Lock | None = None

    def _run_check(self) -> str | None:
        try:
            self.check()
        except SinkError as exc:
            return exc.code.value
        return None

    async def status(self) -> str | None:
        """``None`` = ok, otherwise the generic reason code."""
        if self._lock is None:
            self._lock = anyio.Lock()
        async with self._lock:
            now = self.clock()
            if self._checked_at is None or now - self._checked_at >= self.ttl_s:
                reason = await anyio.to_thread.run_sync(self._run_check)
                if reason != self._reason:
                    if reason is None:
                        logger.info("Health: ok again")
                    else:
                        logger.warning("Health: degraded (%s)", reason)
                self._reason, self._checked_at = reason, self.clock()
            return self._reason


def create_mcp_server(
    settings: McpSettings,
    sink: ReservationFileSink,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> FastMCP:
    mcp = FastMCP(
        SERVER_NAME,
        instructions=INSTRUCTIONS,
        stateless_http=True,
        json_response=True,
        host=settings.mcp_host,
        port=settings.mcp_port,
        max_request_body_size=settings.mcp_max_body_bytes,
        transport_security=build_transport_security(settings),
        log_level="WARNING",
    )

    @mcp.tool(name=TOOL_NAME, description=TOOL_DESCRIPTION, structured_output=True)
    async def record_confirmed_reservation(  # noqa: PLR0917 (the tool's JSON schema)
        reservation_id: Annotated[
            int,
            Field(ge=1, le=MAX_RESERVATION_ID, description="Reservation id (idempotency key)"),
        ],
        name: Annotated[str, Field(min_length=1, max_length=MAX_NAME_INPUT)],
        car_number: Annotated[str, Field(min_length=1, max_length=MAX_PLATE_INPUT)],
        period_start: Annotated[datetime, Field(description="ISO 8601 with UTC offset")],
        period_end: Annotated[datetime, Field(description="ISO 8601 with UTC offset")],
        approved_at: Annotated[datetime, Field(description="ISO 8601 with UTC offset")],
    ) -> WriteResult:
        started = time.perf_counter()
        try:
            entry = ReservationEntry(
                reservation_id=reservation_id,
                name=name,
                car_number=car_number,
                period_start=period_start,
                period_end=period_end,
                approved_at=approved_at,
            )
            outcome = await anyio.to_thread.run_sync(sink.append, entry)
        except (ValidationError, FormatError, OverflowError):
            logger.warning("Reservation #%d refused: invalid input", reservation_id)
            raise ToolError(ErrorCode.INVALID_INPUT.value) from None
        except SinkError as exc:
            logger.error("Reservation #%d not recorded: %s", reservation_id, exc.code.value)
            raise ToolError(exc.code.value) from None
        except OSError as exc:
            logger.error(
                "Reservation #%d not recorded: storage (%s)", reservation_id, type(exc).__name__
            )
            raise ToolError(ErrorCode.STORAGE.value) from None
        except Exception as exc:  # never leak internals (or data) to the caller
            logger.error("Reservation #%d failed: %s", reservation_id, type(exc).__name__)
            raise ToolError(ErrorCode.INTERNAL.value) from None
        logger.info(
            "Reservation #%d %s in %.1f ms",
            reservation_id,
            outcome,
            (time.perf_counter() - started) * 1000,
        )
        return WriteResult(outcome=outcome, reservation_id=reservation_id)

    probe = HealthProbe(sink.check, clock=clock)

    @mcp.custom_route("/health", methods=["GET"], include_in_schema=False)
    async def health(_request: Request) -> JSONResponse:
        if await probe.status() is not None:  # the reason is logged, not published
            return JSONResponse({"status": "degraded", "version": __version__}, status_code=503)
        return JSONResponse({"status": "ok", "version": __version__})

    return mcp


@dataclass
class ServerApp:
    """The secured ASGI app plus what tests and the in-process demo need."""

    app: ASGIApp
    inner: Starlette
    mcp: FastMCP
    sink: ReservationFileSink

    def lifespan(self) -> AbstractAsyncContextManager[None]:
        """Starts the SDK session manager (uvicorn does this via the ASGI lifespan)."""
        return cast(
            "AbstractAsyncContextManager[None]", self.inner.router.lifespan_context(self.inner)
        )


def create_asgi_app(
    settings: McpSettings,
    sink: ReservationFileSink | None = None,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> ServerApp:
    keys = accepted_keys(settings)  # refuses weak / missing keys before anything starts
    sink = sink or sink_from_settings(settings)
    mcp = create_mcp_server(settings, sink, clock=clock)
    inner = mcp.streamable_http_app()
    return ServerApp(wrap(inner, settings, keys, clock=clock), inner, mcp, sink)


def run_server(settings: McpSettings, *, transport: str = "http") -> None:
    """Blocking: serve until interrupted (``parking-mcp serve-mcp``)."""
    check_server_settings(settings)
    sink = sink_from_settings(settings)
    if transport == "stdio":
        # Local inspection only (e.g. MCP Inspector): the parent process is the trust
        # boundary, there is no network listener and therefore no key check.
        create_mcp_server(settings, sink).run(transport="stdio")
        return
    import uvicorn

    server_app = create_asgi_app(settings, sink)
    uvicorn.run(
        server_app.app,
        host=settings.mcp_host,
        port=settings.mcp_port,
        access_log=False,
        server_header=False,
        limit_concurrency=64,
        timeout_keep_alive=5,
        log_level="info",
    )
