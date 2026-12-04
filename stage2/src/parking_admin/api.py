"""Admin REST API (FastAPI). Every ``/admin/*`` route needs the ``X-API-Key`` header.

``GET /health`` is public and only says ``ok`` / ``degraded`` (liveness for Docker);
the counts are behind the key at ``GET /admin/health``.
"""

from __future__ import annotations

import hmac
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Path, Security, status
from fastapi.security import APIKeyHeader
from parking_bot.db import ReservationExpiredError, ReservationNotFoundError, ReservationStateError
from parking_bot.llm import ConfigurationError

from parking_admin import __version__
from parking_admin.config import AdminSettings
from parking_admin.models import (
    AdminDecision,
    DecisionBody,
    DecisionResponse,
    ReplyBody,
    ReplyResponse,
    ReservationView,
)
from parking_admin.notifier import InboundSource
from parking_admin.service import AdminService
from parking_admin.worker import Worker

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
ReservationId = Annotated[int, Path(ge=1, description="Reservation id")]
MIN_API_KEY_LENGTH = 16
#: values from docs/examples that must never protect a running API
PLACEHOLDER_KEYS = frozenset({"change-me", "change-me-dev-key", "changeme", "secret", "admin"})


def require_api_key(settings: AdminSettings) -> bytes:
    """The configured API key; ``ConfigurationError`` if missing, short or a placeholder."""
    key = settings.admin_api_key.get_secret_value() if settings.admin_api_key else ""
    if not key:
        raise ConfigurationError(
            "ADMIN_API_KEY must be set to run the admin API (e.g. in stage2/.env); generate "
            'one with: python -c "import secrets; print(secrets.token_urlsafe(32))"'
        )
    if len(key) < MIN_API_KEY_LENGTH or key.lower() in PLACEHOLDER_KEYS:
        raise ConfigurationError(
            f"ADMIN_API_KEY is too weak: use a random value of at least "
            f"{MIN_API_KEY_LENGTH} characters, not a placeholder"
        )
    return key.encode()


def _conflict(exc: ReservationStateError) -> HTTPException:
    return HTTPException(status.HTTP_409_CONFLICT, f"reservation {exc.describe()}")


def create_app(
    service: AdminService,
    settings: AdminSettings,
    *,
    start_worker: bool = True,
    inbound: InboundSource | None = None,
) -> FastAPI:
    expected = require_api_key(settings)
    worker = Worker(service, interval_s=settings.admin_sweep_interval_s, inbound=inbound)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if start_worker:
            worker.start()
        try:
            yield
        finally:
            worker.stop()

    app = FastAPI(
        title="CityPark Central - admin API",
        version=__version__,
        description="Human-in-the-loop approval of parking reservation requests.",
        lifespan=lifespan,
    )
    app.state.worker = worker

    def require_key(key: Annotated[str | None, Security(_api_key_header)]) -> None:
        if key is None or not hmac.compare_digest(key.encode(), expected):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing API key")

    auth = [Depends(require_key)]

    def not_found(rid: int) -> HTTPException:
        return HTTPException(status.HTTP_404_NOT_FOUND, f"reservation {rid} not found")

    @app.get("/health", tags=["meta"])
    def health() -> dict:
        """``ok``, or ``degraded`` while a request cannot be delivered to the admin."""
        return service.health()

    @app.get("/admin/health", dependencies=auth, tags=["admin"])
    def health_details() -> dict:
        return service.health_details()

    @app.get("/admin/reservations/pending", dependencies=auth, tags=["admin"])
    def pending() -> list[ReservationView]:
        return service.pending()

    @app.get("/admin/reservations/{reservation_id}", dependencies=auth, tags=["admin"])
    def get_reservation(reservation_id: ReservationId) -> ReservationView:
        view = service.get_view(reservation_id)
        if view is None:
            raise not_found(reservation_id)
        return view

    @app.post(
        "/admin/reservations/{reservation_id}/decision",
        dependencies=auth,
        tags=["admin"],
        responses={404: {}, 409: {"description": "already decided differently"}, 410: {}},
    )
    def decide(reservation_id: ReservationId, body: DecisionBody) -> DecisionResponse:
        try:
            result = service.decide(
                AdminDecision(
                    reservation_id=reservation_id,
                    decision=body.decision,
                    reason=body.reason,
                    decided_by=f"rest:{body.decided_by}" if body.decided_by else "rest",
                    source="rest",
                )
            )
        except ReservationNotFoundError:
            raise not_found(reservation_id) from None
        except ReservationStateError as exc:
            raise _conflict(exc) from None
        except ReservationExpiredError:
            raise HTTPException(
                status.HTTP_410_GONE, "the reservation period has already ended"
            ) from None
        return DecisionResponse(applied=result.applied, reservation=service.view(result.record))

    @app.post(
        "/admin/reservations/{reservation_id}/resend",
        dependencies=auth,
        tags=["admin"],
        status_code=status.HTTP_202_ACCEPTED,
    )
    def resend(reservation_id: ReservationId) -> dict:
        try:
            service.resend(reservation_id)
        except ReservationNotFoundError:
            raise not_found(reservation_id) from None
        except ReservationStateError as exc:
            raise _conflict(exc) from None
        return {"queued": True}

    @app.post("/admin/reply", dependencies=auth, tags=["admin"])
    def reply(body: ReplyBody) -> ReplyResponse:
        """Message to the admin agent: a command ("approve 7", "confirm 7", "list") or
        free text ("what is pending?", "reject the second one, we are full")."""
        answer = service.handle_admin_text(body.text, sender="rest", source="rest")
        return ReplyResponse(
            reply=answer.reply,
            intent=answer.intent,
            applied=answer.applied,
            proposals=answer.proposals,
            tool_calls=answer.tool_calls,
        )

    return app
