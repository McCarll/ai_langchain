import threading

import pytest
from parking_mcp.exporter import ExportAttempt
from parking_mcp.outbox import ExportStore

from parking_pipeline.recording import (
    DisabledRecordingGateway,
    InlineRecordingGateway,
    OutboxRecordingGateway,
    RecordingOutcome,
    create_gateway,
    map_attempt,
    outcome_of_row,
)
from tests.conftest import FIXED_NOW, make_settings


class FakeTime:
    """Monotonic clock + sleep: sleeping advances the clock (no real waiting)."""

    def __init__(self) -> None:
        self.now = 0.0
        self.on_sleep = None

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        if self.on_sleep is not None:
            self.on_sleep()


class FakeExporter:
    def __init__(self, store, attempt="written", *, block: threading.Event | None = None):
        self.store, self.attempt, self.block, self.calls = store, attempt, block, 0

    def export_one(self, rid):
        self.calls += 1
        if self.block is not None:
            self.block.wait(5)
        if isinstance(self.attempt, Exception):
            raise self.attempt
        if self.attempt in ("written", "duplicate"):
            self.store.mark_written(rid, self.attempt, "mcp", FIXED_NOW)
        return ExportAttempt(self.attempt, "unreachable" if self.attempt == "deferred" else None)


@pytest.fixture
def store(session_factory) -> ExportStore:
    return ExportStore(session_factory)


def inline(store, exporter, time_=None, wait_s=2.0):
    time_ = time_ or FakeTime()
    return InlineRecordingGateway(
        exporter,
        store,
        lambda: FIXED_NOW,
        wait_s=wait_s,
        poll_s=0.1,
        sleep=time_.sleep,
        monotonic=time_.monotonic,
    )


@pytest.mark.parametrize(
    ("attempt", "status", "wrote"),
    [("written", "written", True), ("duplicate", "duplicate", True),
     ("deferred", "deferred", False), ("failed", "failed", False),
     ("skipped", "skipped", False)],
)  # fmt: skip
def test_inline_maps_the_attempt(store, attempt, status, wrote):
    gateway = inline(store, FakeExporter(store, attempt))
    try:
        outcome = gateway.record(7)
    finally:
        gateway.close()
    assert (outcome.status, outcome.via, outcome.wrote) == (status, "inline", wrote)
    assert store.get(7) is not None  # always enqueued first (idempotent)


def test_inline_busy_polls_until_the_worker_wrote_it(store):
    time_ = FakeTime()
    gateway = inline(store, FakeExporter(store, "busy"), time_)
    polls = []

    def worker_writes() -> None:
        polls.append(1)
        if len(polls) == 3:
            store.mark_written(7, "written", "mcp", FIXED_NOW)

    time_.on_sleep = worker_writes
    try:
        outcome = gateway.record(7)
    finally:
        gateway.close()
    assert (outcome.status, outcome.wrote) == ("written", False) and len(polls) == 3


def test_inline_hung_write_is_deferred_after_the_wait(store):
    block = threading.Event()
    gateway = inline(store, FakeExporter(store, "written", block=block), wait_s=0.2)
    try:
        outcome = gateway.record(7)
        assert outcome.status == "deferred" and outcome.via == "inline"
    finally:
        block.set()  # the late write still lands in the outbox
        gateway.close()
    assert store.get(7).status == "written"


def test_inline_never_raises(store):
    gateway = inline(store, FakeExporter(store, RuntimeError("boom")))
    try:
        outcome = gateway.record(7)
    finally:
        gateway.close()
    assert (outcome.status, outcome.error_code) == ("failed", "RuntimeError")


def test_outbox_gateway_waits_for_the_worker(store):
    time_ = FakeTime()
    gateway = OutboxRecordingGateway(
        store, lambda: FIXED_NOW, wait_s=1.0, poll_s=0.1, sleep=time_.sleep,
        monotonic=time_.monotonic,
    )  # fmt: skip
    time_.on_sleep = lambda: store.mark_written(7, "duplicate", "mcp", FIXED_NOW)
    outcome = gateway.record(7)
    assert (outcome.status, outcome.via, outcome.wrote) == ("duplicate", "outbox", False)


def test_outbox_gateway_deferred_or_failed_after_the_wait(store):
    time_ = FakeTime()
    gateway = OutboxRecordingGateway(
        store, lambda: FIXED_NOW, wait_s=0.5, poll_s=0.1, sleep=time_.sleep,
        monotonic=time_.monotonic,
    )  # fmt: skip
    assert gateway.record(7).status == "deferred"
    store.mark_failed(8, "x", FIXED_NOW, max_attempts=1)  # no row yet: no-op
    store.enqueue(8, FIXED_NOW)
    store.mark_failed(8, "unreachable: ConnectError", FIXED_NOW, max_attempts=1)
    outcome = gateway.record(8)
    assert (outcome.status, outcome.error_code) == ("failed", "unreachable")
    broken = OutboxRecordingGateway(None, lambda: FIXED_NOW, wait_s=0.1)  # type: ignore[arg-type]
    assert broken.record(9).status == "failed"


def test_disabled_gateway_and_helpers(store):
    assert DisabledRecordingGateway().record(3) == RecordingOutcome("disabled", 3, "disabled")
    assert map_attempt(ExportAttempt("busy")) == "deferred"
    assert map_attempt(ExportAttempt("written")) == "written"
    assert outcome_of_row(None, 1, "inline") is None
    store.enqueue(1, FIXED_NOW)
    assert outcome_of_row(store.get(1), 1, "inline") is None  # still open
    store.mark_skipped(1, "cancelled", FIXED_NOW)
    assert outcome_of_row(store.get(1), 1, "inline").status == "skipped"


def test_create_gateway_by_mode(tmp_path, store):
    settings = make_settings(tmp_path)
    exporter = FakeExporter(store)
    gateway = create_gateway(settings, exporter=exporter, store=store, clock=lambda: FIXED_NOW)
    assert isinstance(gateway, InlineRecordingGateway)
    gateway.close()
    outbox = create_gateway(
        settings, exporter=None, store=store, clock=lambda: FIXED_NOW, mode="outbox"
    )
    assert isinstance(outbox, OutboxRecordingGateway)
    off = make_settings(tmp_path, mcp_export_mode="off")
    assert isinstance(
        create_gateway(off, exporter=None, store=store, clock=lambda: FIXED_NOW),
        DisabledRecordingGateway,
    )
    with pytest.raises(ValueError, match="exporter"):
        create_gateway(settings, exporter=None, store=store, clock=lambda: FIXED_NOW)
