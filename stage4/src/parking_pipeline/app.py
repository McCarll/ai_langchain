"""Orchestrator HTTP API: the stage 2/3 admin API plus the customer chat.

* stage 2 routes ``/admin/*`` (``X-API-Key``) + worker, stage 3 ``/admin/exports*``;
* customer chat (``X-Chat-Key``), running the pipeline graph in THIS process (single
  owner of the checkpoints): ``POST /chat/sessions`` mints a conversation token,
  ``POST /chat`` (``thread_id`` = that token, or omitted: a new conversation) and
  ``GET /chat/{token}/notices``. Tokens are signed by the server (``sessions.py``), so
  the shared chat key alone does not give access to another customer's conversation;
* limits: per conversation, global (all customers) and new conversations per minute,
  all with bounded memory; request bodies above ``PIPELINE_MAX_BODY_BYTES`` get 413
  before any parsing;
* ``GET /pipeline/health`` (public: status + version, cached; components with
  ``X-API-Key``), ``GET /admin/pipeline/health``, ``/admin/pipeline/trace/{id}``,
  ``/admin/pipeline/traces``, ``/admin/pipeline/graph``, ``/admin/pipeline/openapi.json``.
  ``/docs`` and ``/openapi.json`` are off unless ``PIPELINE_API_DOCS=true``.

Handlers are plain ``def`` (Starlette's thread pool); the per-thread lock of the
chatbot serialises one conversation. Error bodies are generic: exception texts may
contain customer data and are only logged by type.
"""

from __future__ import annotations

import hmac
import logging
import sqlite3
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Security, status
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.security import APIKeyHeader
from parking_admin.api import require_api_key
from pydantic import BaseModel, Field
from sqlalchemy.exc import OperationalError
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from parking_pipeline.config import PipelineSettings, require_chat_key
from parking_pipeline.graph import export_mermaid
from parking_pipeline.runtime import PipelineRuntime
from parking_pipeline.sessions import (
    THREAD_TOKEN_PATTERN,
    SlidingWindowLimiter,
    ThreadTokens,
    thread_secret,
)
from parking_pipeline.timing import thread_hash

logger = logging.getLogger(__name__)
_chat_key_header = APIKeyHeader(name="X-Chat-Key", auto_error=False)
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
ThreadToken = Annotated[
    str,
    Path(pattern=THREAD_TOKEN_PATTERN, description="Conversation token from POST /chat"),
]
ReservationId = Annotated[int, Path(ge=1, description="Reservation id")]
MAX_LIMITER_THREADS = 10_000
#: compatibility name: the per-conversation limiter of earlier versions
ThreadRateLimiter = SlidingWindowLimiter


class ChatBody(BaseModel):
    thread_id: str | None = Field(
        default=None,
        pattern=THREAD_TOKEN_PATTERN,
        description="Conversation token returned by an earlier call; omit it to start one",
    )
    message: str = Field(min_length=1)


class ChatResponse(BaseModel):
    thread_id: str = Field(description="Conversation token: send it with the next message")
    reply: str
    intent: str | None
    blocked: bool
    awaiting_admin: bool
    reservation_id: int | None
    notices: list[str]
    latency_ms: float


class NoticesResponse(BaseModel):
    notices: list[str]


class SessionResponse(BaseModel):
    thread_id: str = Field(description="Conversation token for POST /chat and the notices")


class BodySizeLimit:
    """ASGI middleware: 413 for bodies above ``max_bytes`` before anything parses them.

    ``Content-Length`` is checked up front; a chunked body is counted while it is read
    and the request is cut off as soon as it passes the limit.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    too_big = int(value) > self.max_bytes
                except ValueError:
                    too_big = True
                if too_big:
                    await self._refuse(scope, receive, send)
                    return
        seen = 0

        async def limited() -> Message:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.max_bytes:
                    raise _BodyTooLarge(413, f"request body larger than {self.max_bytes} bytes")
            return message

        try:
            await self.app(scope, limited, send)
        except _BodyTooLarge:
            await self._refuse(scope, receive, send)

    async def _refuse(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse(
            {"detail": f"request body larger than {self.max_bytes} bytes"},
            status_code=413,  # named differently across Starlette versions
        )
        await response(scope, receive, send)


class _BodyTooLarge(HTTPException):
    """Raised from ``receive``: FastAPI re-raises HTTP exceptions met while reading
    the body (anything else becomes a 400), so the route answers 413."""


def _is_storage_error(exc: BaseException) -> bool:
    return isinstance(exc, OperationalError | sqlite3.OperationalError | sqlite3.DatabaseError)


def create_pipeline_app(
    runtime: PipelineRuntime,
    settings: PipelineSettings,
    *,
    start_background: bool = True,
    start_resumer: bool = True,
) -> FastAPI:
    """``start_background``: worker + resumer threads (tests drive them by hand)."""
    from parking_mcp.wiring import create_admin_app

    chat_key = require_chat_key(settings)
    admin_key = require_api_key(settings)
    app = create_admin_app(
        runtime.service, runtime.exporter, settings, start_worker=start_background
    )
    app.title = "CityPark Central - orchestrator"
    app.description = (
        "One LangGraph: customer chat (RAG + booking) -> administrator approval -> "
        "MCP recording. Admin routes need X-API-Key, chat routes X-Chat-Key."
    )
    runtime.attach_worker(
        app.state.worker, expected=start_background, resumer=start_background and start_resumer
    )
    admin_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(the_app: FastAPI) -> AsyncIterator[None]:
        async with admin_lifespan(the_app):
            if start_background and start_resumer:
                runtime.resumer.start()
            try:
                yield
            finally:
                runtime.resumer.stop()

    app.router.lifespan_context = lifespan
    if not settings.pipeline_api_docs:
        _remove_public_docs(app)
    add_chat_routes(app, runtime, settings, chat_key)
    add_pipeline_routes(app, runtime, settings, admin_key)
    app.add_middleware(BodySizeLimit, max_bytes=settings.pipeline_max_body_bytes)
    return app


def _remove_public_docs(app: FastAPI) -> None:
    """Drop ``/docs``, ``/redoc``, ``/openapi.json`` (they list every admin route)."""
    public = {app.docs_url, app.redoc_url, app.openapi_url, app.swagger_ui_oauth2_redirect_url}
    app.router.routes[:] = [
        route for route in app.router.routes if getattr(route, "path", None) not in public
    ]
    app.docs_url = app.redoc_url = app.swagger_ui_oauth2_redirect_url = None


def add_chat_routes(
    app: FastAPI, runtime: PipelineRuntime, settings: PipelineSettings, chat_key: bytes
) -> None:
    tokens = ThreadTokens(thread_secret(settings))
    per_thread = SlidingWindowLimiter(
        settings.pipeline_chat_rate_per_min, max_keys=MAX_LIMITER_THREADS
    )
    overall = SlidingWindowLimiter(settings.pipeline_chat_global_rate_per_min, max_keys=1)
    new_sessions = SlidingWindowLimiter(settings.pipeline_chat_sessions_per_min, max_keys=1)
    bot = runtime.bot
    app.state.thread_tokens = tokens

    def require_chat(key: Annotated[str | None, Security(_chat_key_header)]) -> None:
        if key is None or not hmac.compare_digest(key.encode(), chat_key):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing chat key")
        if not overall.allow("all"):
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "server busy, try again")

    chat_auth = [Depends(require_chat)]

    def failure(exc: Exception, what: str, thread_id: str) -> HTTPException:
        logger.error(
            "%s failed for thread %s: %s", what, thread_hash(thread_id), type(exc).__name__
        )
        if _is_storage_error(exc):
            return HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "storage temporarily unavailable"
            )
        return HTTPException(status.HTTP_502_BAD_GATEWAY, "the assistant could not answer")

    def conversation(token: str | None) -> tuple[str, str]:
        """``(token, internal thread id)``: verified, or a new one (rate-limited)."""
        if token is None:
            if not new_sessions.allow("all"):
                raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "too many new conversations")
            return tokens.mint()
        thread_id = tokens.verify(token)
        if thread_id is None:
            # same answer for "forged" and "unknown": no oracle for valid ids
            raise HTTPException(status.HTTP_403_FORBIDDEN, "unknown conversation")
        return token, thread_id

    @app.post(
        "/chat/sessions",
        dependencies=chat_auth,
        tags=["chat"],
        status_code=status.HTTP_201_CREATED,
        responses={401: {}, 429: {}},
    )
    def new_session() -> SessionResponse:
        """Start a conversation; the token is its only handle (keep it private)."""
        return SessionResponse(thread_id=conversation(None)[0])

    @app.post(
        "/chat",
        dependencies=chat_auth,
        tags=["chat"],
        responses={401: {}, 403: {}, 413: {}, 422: {}, 429: {}, 502: {}, 503: {}},
    )
    def chat(body: ChatBody) -> ChatResponse:
        """One customer message; the reply includes decisions not delivered yet."""
        if len(body.message) > settings.pipeline_chat_max_message_chars:
            raise HTTPException(
                422,
                f"message longer than {settings.pipeline_chat_max_message_chars} characters",
            )
        token, thread_id = conversation(body.thread_id)
        if not per_thread.allow(f"m:{thread_id}"):
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "too many messages")
        started = time.perf_counter()
        try:
            reply = bot.ask(body.message, thread_id)
        except Exception as exc:
            raise failure(exc, "Chat turn", thread_id) from None
        return ChatResponse(
            thread_id=token,
            reply=reply.text,
            intent=reply.intent,
            blocked=reply.blocked,
            awaiting_admin=reply.awaiting_admin,
            reservation_id=reply.last_reservation_id,
            notices=reply.notices,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )

    @app.get(
        "/chat/{thread_id}/notices",
        dependencies=chat_auth,
        tags=["chat"],
        responses={401: {}, 403: {}, 429: {}, 502: {}, 503: {}},
    )
    def notices(thread_id: ThreadToken) -> NoticesResponse:
        """Administrator decisions for this conversation (each delivered once)."""
        _, internal = conversation(thread_id)
        if not per_thread.allow(f"n:{internal}"):
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "polling too fast")
        try:
            return NoticesResponse(notices=bot.collect_notices(internal))
        except Exception as exc:
            raise failure(exc, "Notice poll", internal) from None


def add_pipeline_routes(
    app: FastAPI, runtime: PipelineRuntime, settings: PipelineSettings, admin_key: bytes
) -> None:
    bot = runtime.bot

    def valid_admin(key: str | None) -> bool:
        return key is not None and hmac.compare_digest(key.encode(), admin_key)

    def require_admin(key: Annotated[str | None, Security(_api_key_header)]) -> None:
        if not valid_admin(key):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing API key")

    admin_auth = [Depends(require_admin)]

    @app.get("/pipeline/health", tags=["meta"])
    def pipeline_health(key: Annotated[str | None, Security(_api_key_header)] = None) -> dict:
        """``ok`` / ``degraded`` / ``down`` and the version; per-component statuses
        only with ``X-API-Key``. Cached for ``PIPELINE_HEALTH_CACHE_S`` (cheap to poll)."""
        health = runtime.cached_health(settings.pipeline_health_cache_s).to_dict()
        if not valid_admin(key):
            health.pop("components")
        return health

    @app.get("/admin/pipeline/health", dependencies=admin_auth, tags=["pipeline"])
    def pipeline_health_details(
        probe_mcp: Annotated[bool, Query(description="handshake with the MCP server")] = False,
    ) -> dict:
        return runtime.health_details(probe_mcp=probe_mcp)

    @app.get("/admin/pipeline/trace/{reservation_id}", dependencies=admin_auth, tags=["pipeline"])
    def trace(reservation_id: ReservationId) -> dict:
        found = bot.pipeline_status(reservation_id)
        if found is None:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND, f"reservation {reservation_id} not found"
            )
        return found.to_dict()

    @app.get("/admin/pipeline/traces", dependencies=admin_auth, tags=["pipeline"])
    def traces(limit: Annotated[int, Query(ge=1, le=500)] = 50) -> list[dict]:
        return [t.to_dict() for t in runtime.trace.recent(limit)]

    @app.get(
        "/admin/pipeline/graph",
        dependencies=admin_auth,
        tags=["pipeline"],
        response_class=PlainTextResponse,
    )
    def graph(xray: bool = False) -> str:
        """Mermaid source of the running graph."""
        return export_mermaid(bot.graph, xray=xray)

    @app.get("/admin/pipeline/openapi.json", dependencies=admin_auth, tags=["pipeline"])
    def openapi_schema() -> dict:
        """The OpenAPI schema (``/openapi.json`` is off unless ``PIPELINE_API_DOCS``)."""
        return app.openapi()
