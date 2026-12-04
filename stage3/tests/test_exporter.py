"""Exporter as a stage 2 extension: real repositories, real AdminService, real MCP app."""

from __future__ import annotations

import logging
import threading
from datetime import timedelta

from parking_admin.worker import Worker
from parking_bot.db import create_db_engine, create_session_factory, init_db
from parking_bot.db.models import Reservation, ReservationStatus
from sqlalchemy import update

from parking_mcp.exporter import ReservationExporter, is_exportable
from parking_mcp.formatting import parse_line
from parking_mcp.models import ErrorCode
from parking_mcp.writers import WriteError
from tests.conftest import SEED_SQL
from tests.helpers import START, approve, reserve


def test_approve_then_tick_writes_the_exact_line(exporter, service, repository, sink):
    rid = reserve(repository).id
    approve(service, rid)
    assert exporter.store.get(rid).status == "queued"  # hook: queued, nothing written yet
    assert sink.lines() == []
    Worker(service, interval_s=1).run_once()  # the stage 2 worker ticks the extension
    assert sink.lines() == [
        "John Smith | AB-123-CD | 2030-01-08 09:00 - 2030-01-08 17:00 | 2030-01-07 10:00:00+01:00"
    ]
    row = exporter.store.get(rid)
    assert (row.status, row.outcome, row.writer) == ("written", "written", "mcp")
    assert service.health()["status"] == "ok"


def test_reject_and_pending_write_nothing(exporter, service, repository, sink, clock):
    approve(service, reserve(repository, plate="AA-1").id, "reject")
    reserve(repository, plate="AA-2")
    clock.advance(seconds=service.settings.admin_decision_timeout_s + 1)
    service.sweep()
    for _ in range(3):
        service.tick_extensions()
    assert sink.lines() == [] and exporter.store.counts()["queued"] == 0


def test_replayed_approval_still_one_line(exporter, service, repository, sink):
    rid = reserve(repository).id
    approve(service, rid)
    service.tick_extensions()
    assert not approve(service, rid).applied  # replay calls the hook again
    service.tick_extensions()
    assert len(sink.lines()) == 1


def test_hook_exception_does_not_break_decide(exporter, service, repository, monkeypatch, caplog):
    def boom(*_args):
        raise RuntimeError("db down")

    monkeypatch.setattr(exporter.store, "enqueue", boom)
    rid = reserve(repository).id
    assert approve(service, rid).applied
    assert "Extension mcp_export failed" in caplog.text


def test_lost_hook_is_healed_by_the_reconciler(exporter, service, repository, sink, caplog):
    service.extensions.remove(exporter)
    rid = reserve(repository).id
    approve(service, rid)
    service.extensions.append(exporter)
    assert exporter.store.get(rid) is None
    service.tick_extensions()
    assert len(sink.lines()) == 1 and "not queued; queued now" in caplog.text


def test_mcp_down_degrades_then_writes_exactly_once(
    exporter, service, repository, sink, server, clock, caplog
):
    server.down = True
    rid = reserve(repository).id
    approve(service, rid)
    service.tick_extensions()
    assert exporter.store.get(rid).status == "queued"
    assert exporter.store.get(rid).last_error == "unreachable: ConnectError"
    for _ in range(3):
        clock.advance(seconds=9)
        service.tick_extensions()
    assert exporter.store.get(rid).status == "failed"
    assert service.health()["status"] == "degraded"
    assert service.health_details()["extensions"]["mcp_export"]["failed"] == 1
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1  # ERROR once when the row becomes failed
    server.down = False
    clock.advance(seconds=9)
    service.tick_extensions()
    service.tick_extensions()
    assert len(sink.lines()) == 1 and exporter.store.get(rid).status == "written"
    assert service.health()["status"] == "ok"


class LoseReplyOnce:
    """The server wrote the line but the reply never reached the exporter."""

    def __init__(self, inner) -> None:
        self.inner, self.name, self.done = inner, inner.name, False

    def write(self, entry):
        result = self.inner.write(entry)
        if not self.done:
            self.done = True
            raise WriteError(ErrorCode.TIMEOUT)
        return result

    def check(self):
        return True

    def close(self):
        pass


def test_crash_after_server_write_gives_duplicate(exporter, service, repository, sink, clock):
    exporter.writer = LoseReplyOnce(exporter.writer)
    rid = reserve(repository).id
    approve(service, rid)
    service.tick_extensions()
    assert exporter.store.get(rid).status == "queued" and len(sink.lines()) == 1
    clock.advance(seconds=3)
    service.tick_extensions()
    assert exporter.store.get(rid).outcome == "duplicate" and len(sink.lines()) == 1


def test_cancelled_before_dispatch_is_skipped(exporter, service, repository, engine, sink):
    rid = reserve(repository).id
    approve(service, rid)
    with engine.begin() as conn:
        conn.execute(
            update(Reservation)
            .where(Reservation.id == rid)
            .values(status=ReservationStatus.CANCELLED)
        )
    service.tick_extensions()
    assert exporter.store.get(rid).status == "skipped" and sink.lines() == []


def test_unexpected_writer_bug_keeps_the_row(exporter, service, repository, sink, clock):
    class Buggy:
        name = "mcp"

        def write(self, entry):
            raise KeyError("bug")

        def check(self):
            return True

        def close(self):
            pass

    real = exporter.writer
    exporter.writer = Buggy()
    rid = reserve(repository).id
    approve(service, rid)
    service.tick_extensions()
    assert exporter.store.get(rid).last_error == "internal: KeyError"
    exporter.writer = real
    clock.advance(seconds=3)
    service.tick_extensions()
    assert len(sink.lines()) == 1


def test_notify_called_once_on_first_write(service, admin_repo, store, writer, settings, clock):
    messages = []
    exporter = ReservationExporter(
        admin_repo=admin_repo,
        store=store,
        writer=writer,
        settings=settings,
        clock=clock,
        notify=messages.append,
    )
    service.extensions.append(exporter)
    rid = reserve(service.repo).id
    approve(service, rid)
    exporter.tick()
    exporter.tick()
    assert messages == [f"Reservation #{rid} saved to the reservations file."]


def test_flush_requeue_and_backfill(exporter, service, repository, sink, clock):
    rid = reserve(repository).id
    approve(service, rid)
    assert exporter.flush()["written"] == 1
    assert exporter.requeue(rid) is False
    # an approval older than the lookback is only exported by an explicit backfill
    old = reserve(repository, plate="OLD-1", start=START + timedelta(days=3)).id
    service.extensions.remove(exporter)
    approve(service, old)
    clock.advance(hours=48)
    assert exporter.reconcile() == 0
    assert exporter.backfill(clock() - timedelta(days=5)) == 1
    exporter.dispatch_once()
    assert len(sink.lines()) == 2


def test_build_entry_uses_car_park_zone(exporter, service, repository):
    rid = reserve(repository).id
    record = approve(service, rid).record
    built = exporter.build_entry(record)
    assert built.name == "John Smith" and built.period_start.utcoffset() == timedelta(hours=1)
    assert is_exportable(record)


def test_restart_continues_and_parallel_approvals_are_unique(
    tmp_path, settings, writer, sink, clock
):
    from parking_admin.admin_agent import AdminAgent
    from parking_admin.notifier import ConsoleNotifier
    from parking_admin.service import AdminService
    from parking_admin.store import EscalationStore
    from parking_bot.db import ParkingRepository, ReservationAdminRepository

    from parking_mcp.outbox import ExportStore

    engine = create_db_engine(f"sqlite:///{tmp_path / 'shared.db'}")
    init_db(engine, SEED_SQL)
    EscalationStore.ensure_schema(engine)
    ExportStore.ensure_schema(engine)
    repository = ParkingRepository(create_session_factory(engine))
    admin_repo = ReservationAdminRepository(repository.session_factory)
    settings = settings.model_copy(update={"mcp_export_batch": 7})
    service = AdminService(
        admin_repo=admin_repo,
        repo=repository,
        store=EscalationStore(repository.session_factory),
        notifier=ConsoleNotifier(),
        agent=AdminAgent(None),
        settings=settings,
        clock=clock,
    )

    def new_exporter():
        return ReservationExporter(
            admin_repo=admin_repo,
            store=ExportStore(repository.session_factory),
            writer=writer,
            settings=settings,
            clock=clock,
        )

    service.extensions.append(new_exporter())
    rids = [
        reserve(repository, plate=f"PA-{i:03d}", start=START + timedelta(days=i)).id
        for i in range(30)
    ]
    threads = [
        threading.Thread(target=lambda part=rids[i::5]: [approve(service, r) for r in part])
        for i in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    service.tick_extensions()  # one batch of 7, then the "process" restarts
    assert service.extensions[0].store.counts()["written"] == 7
    service.extensions[:] = [new_exporter()]
    workers = [threading.Thread(target=service.tick_extensions) for _ in range(4)]
    for t in workers:
        t.start()
    for t in workers:
        t.join()
    for _ in range(4):
        service.tick_extensions()
    engine.dispose()
    lines = sink.lines()
    plates = [parse_line(line)[1] for line in lines]
    assert len(lines) == 30 and len(set(plates)) == 30


def test_round_stops_at_the_first_transient_failure(exporter, service, repository, server):
    server.down = True
    for i in range(4):
        approve(service, reserve(repository, plate=f"TR-{i}", start=START + timedelta(days=i)).id)
    calls_before = server.calls
    exporter.dispatch_once()
    assert server.calls - calls_before == 1  # one timeout at most per tick, not one per row
    assert exporter.store.counts()["queued"] == 4


def test_failing_notice_does_not_stop_the_round(
    service, admin_repo, store, writer, settings, clock
):
    """Review m7: any notifier exception is best effort; the other rows are written."""

    def broken(_text):
        raise RuntimeError("telegram down")

    exporter = ReservationExporter(
        admin_repo=admin_repo,
        store=store,
        writer=writer,
        settings=settings,
        clock=clock,
        notify=broken,
    )
    service.extensions.append(exporter)
    ids = [
        reserve(service.repo, plate=f"AB-{n}-CD", start=START + timedelta(days=n)).id
        for n in (1, 2)
    ]
    for rid in ids:
        approve(service, rid)
    assert exporter.dispatch_once() == 2
    assert all(store.get(rid).status == "written" for rid in ids)


def test_export_one_writes_now_and_replays_as_duplicate(exporter, service, repository, sink):
    rid = reserve(repository).id
    approve(service, rid)
    attempt = exporter.export_one(rid)
    assert (attempt.status, attempt.error_code) == ("written", None)
    assert len(sink.lines()) == 1
    assert exporter.export_one(rid).status == "written"  # final row: reported, not rewritten
    assert len(sink.lines()) == 1


def test_export_one_after_a_lost_reply_is_duplicate(exporter, service, repository, sink, clock):
    exporter.writer = LoseReplyOnce(exporter.writer)
    rid = reserve(repository).id
    approve(service, rid)
    assert exporter.export_one(rid).status == "deferred"  # line written, reply lost
    clock.advance(seconds=3)
    assert exporter.export_one(rid).status == "duplicate"  # the journal answers the replay
    assert len(sink.lines()) == 1


def test_export_one_busy_while_the_worker_holds_the_lease(exporter, service, repository, clock):
    rid = reserve(repository).id
    approve(service, rid)
    assert exporter.store.claim_due(clock(), lease_s=120)  # the worker claimed it
    assert exporter.export_one(rid).status == "busy"
    assert exporter.export_one(999).status == "skipped"  # never queued
    assert exporter.export_one(999).error_code == "not_queued"


def test_export_one_deferred_failed_and_skipped(exporter, service, repository, server, clock):
    server.down = True
    rid = reserve(repository).id
    approve(service, rid)
    attempt = exporter.export_one(rid)
    assert (attempt.status, attempt.error_code) == ("deferred", "unreachable")
    retry = exporter.export_one(rid)  # back-off running: deferred at once, no wait
    assert (retry.status, retry.error_code) == ("deferred", "unreachable")
    server.down = False
    clock.advance(seconds=3)
    assert exporter.export_one(rid).status == "written"

    bad = reserve(repository, plate="BB-22").id
    approve(service, bad)
    exporter.writer = AlwaysInvalid()
    attempt = exporter.export_one(bad)
    assert (attempt.status, attempt.error_code) == ("failed", "invalid_input")

    rejected = reserve(repository, plate="CC-33").id
    approve(service, rejected, "reject")
    exporter.store.enqueue(rejected, clock())  # e.g. queued by hand: never exportable
    assert exporter.export_one(rejected).status == "skipped"


class AlwaysInvalid:
    name = "mcp"

    def write(self, entry):
        raise WriteError(ErrorCode.INVALID_INPUT)

    def check(self):
        return True

    def close(self):
        pass


def test_attempt_helpers_map_rows():
    from parking_mcp.exporter import attempt_of, error_code
    from parking_mcp.outbox import Export

    def row(status, outcome=None, last_error=None):
        return Export(7, status, 1, outcome, "mcp", START, None, None, last_error)

    assert attempt_of(row("written", "duplicate")).status == "duplicate"
    assert attempt_of(row("skipped")).status == "skipped"
    assert attempt_of(row("queued", last_error="timeout: x")).error_code == "timeout"
    assert error_code(row("failed", last_error="weird text")) == "internal"
    assert error_code(row("queued")) is None
