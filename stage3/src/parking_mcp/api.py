"""Export routes added to the stage 2 admin API (same ``X-API-Key`` protection).

``GET /admin/exports`` lists the outbox (ids, states, codes; no names or plates),
``POST /admin/exports/{id}/retry`` queues a row again (e.g. after fixing the server).
"""

from __future__ import annotations

import hmac
from datetime import datetime
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Security, status
from fastapi.security import APIKeyHeader
from parking_admin.api import require_api_key
from parking_admin.config import AdminSettings
from pydantic import BaseModel

from parking_mcp.exporter import ReservationExporter
from parking_mcp.outbox import Export

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
ReservationId = Annotated[int, Path(ge=1, description="Reservation id")]


class ExportView(BaseModel):
    reservation_id: int
    status: str
    attempts: int
    outcome: str | None
    writer: str | None
    queued_at: datetime
    written_at: datetime | None
    last_error: str | None

    @classmethod
    def of(cls, export: Export) -> ExportView:
        return cls(
            reservation_id=export.reservation_id,
            status=export.status,
            attempts=export.attempts,
            outcome=export.outcome,
            writer=export.writer,
            queued_at=export.queued_at,
            written_at=export.written_at,
            last_error=export.last_error,
        )


def add_export_routes(app: FastAPI, exporter: ReservationExporter, settings: AdminSettings) -> None:
    expected = require_api_key(settings)

    def require_key(key: Annotated[str | None, Security(_api_key_header)]) -> None:
        if key is None or not hmac.compare_digest(key.encode(), expected):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing API key")

    auth = [Depends(require_key)]

    @app.get("/admin/exports", dependencies=auth, tags=["exports"])
    def list_exports(limit: Annotated[int, Query(ge=1, le=500)] = 50) -> list[ExportView]:
        """Recent rows of the export outbox (newest first)."""
        return [ExportView.of(e) for e in exporter.store.list_recent(limit)]

    @app.post(
        "/admin/exports/{reservation_id}/retry",
        dependencies=auth,
        tags=["exports"],
        status_code=status.HTTP_202_ACCEPTED,
        responses={404: {}, 409: {"description": "already written"}},
    )
    def retry(reservation_id: ReservationId) -> dict:
        if exporter.store.get(reservation_id) is None:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND, f"no export row for reservation {reservation_id}"
            )
        if not exporter.requeue(reservation_id):
            raise HTTPException(status.HTTP_409_CONFLICT, "the reservation is already written")
        return {"queued": True}
