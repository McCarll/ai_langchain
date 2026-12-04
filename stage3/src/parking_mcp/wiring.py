"""Composition of the admin process with the export extension (``serve-admin``)."""

from __future__ import annotations

import logging
from collections.abc import Callable

from fastapi import FastAPI
from langchain_core.language_models import BaseChatModel
from parking_admin.chatbot import engine_of
from parking_admin.config import AdminSettings
from parking_admin.notifier import Notifier, NotifierError
from parking_admin.service import AdminService, create_admin_service
from parking_bot.db import ParkingRepository
from parking_bot.reservation import Clock

from parking_mcp.config import McpSettings
from parking_mcp.exporter import ReservationExporter
from parking_mcp.outbox import ExportStore
from parking_mcp.writers import HttpClientFactory, create_writer

logger = logging.getLogger(__name__)


def admin_notify(notifier: Notifier) -> Callable[[str], None]:
    """Tell the administrator channel that a line was written (best effort)."""

    def notify(text: str) -> None:
        try:
            notifier.send_text(text)
        except NotifierError as exc:
            logger.warning("Could not tell the admin channel about the export: %s", exc)

    return notify


def attach_exporter(
    service: AdminService,
    settings: McpSettings,
    *,
    http_client_factory: HttpClientFactory | None = None,
    closers: list[Callable[[], None]] | None = None,
) -> ReservationExporter | None:
    """Create the outbox table, the writer and the exporter; register it on ``service``."""
    ExportStore.ensure_schema(engine_of(service.repo))
    writer = create_writer(settings, http_client_factory=http_client_factory)
    if writer is None:  # MCP_EXPORT_MODE=off: stage 2 behaviour
        return None
    if closers is not None:
        closers.append(writer.close)
    exporter = ReservationExporter(
        admin_repo=service.admin_repo,
        store=ExportStore(service.repo.session_factory),
        writer=writer,
        settings=settings,
        clock=service.clock,
        notify=admin_notify(service.notifier),
    )
    service.extensions.append(exporter)
    return exporter


def create_admin_with_export(
    settings: McpSettings,
    *,
    notifier: Notifier | None = None,
    repository: ParkingRepository | None = None,
    clock: Clock | None = None,
    llm_factory: Callable[[AdminSettings], BaseChatModel] | None = None,
    http_client_factory: HttpClientFactory | None = None,
) -> tuple[AdminService, ReservationExporter | None, list[Callable[[], None]]]:
    """Stage 2's ``create_admin_service`` + the export extension (unless mode ``off``)."""
    service, closers = create_admin_service(
        settings, notifier=notifier, repository=repository, clock=clock, llm_factory=llm_factory
    )
    try:
        exporter = attach_exporter(
            service, settings, http_client_factory=http_client_factory, closers=closers
        )
    except BaseException:
        while closers:
            closers.pop()()
        raise
    return service, exporter, closers


def create_admin_app(
    service: AdminService,
    exporter: ReservationExporter | None,
    settings: McpSettings,
    *,
    start_worker: bool = True,
) -> FastAPI:
    """Stage 2's admin API (+ worker, which also ticks the exporter) + export routes."""
    from parking_admin.api import create_app
    from parking_admin.notifier.telegram import TelegramNotifier

    from parking_mcp.api import add_export_routes

    inbound = service.notifier if isinstance(service.notifier, TelegramNotifier) else None
    app = create_app(service, settings, start_worker=start_worker, inbound=inbound)
    if exporter is not None:
        add_export_routes(app, exporter, settings)
    return app
