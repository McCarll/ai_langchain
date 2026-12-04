import threading
from datetime import timedelta

from parking_bot.db import ReservationStatus, create_db_engine
from parking_bot.db.session import DEMO_THREAD_ID

from parking_mcp.outbox import ExportStore
from tests.helpers import FIXED_NOW, approve, reserve

NOW = FIXED_NOW


def test_enqueue_is_idempotent(store):
    assert store.enqueue(7, NOW) is True
    assert store.enqueue(7, NOW) is False
    row = store.get(7)
    assert row.status == "queued" and row.attempts == 0
    assert store.get(8) is None
    assert store.counts() == {"queued": 1, "written": 0, "failed": 0, "skipped": 0}


def test_claim_is_leased_once_and_lease_expires(store):
    store.enqueue(1, NOW)
    store.enqueue(2, NOW + timedelta(seconds=1))
    first = store.claim_due(NOW, lease_s=60)
    assert [e.reservation_id for e in first] == [1, 2]  # oldest first
    assert store.claim_due(NOW) == []  # leased
    again = store.claim_due(NOW + timedelta(seconds=61))
    assert [e.reservation_id for e in again] == [1, 2]  # a crashed worker's lease ran out


def test_concurrent_claimers_get_each_row_once(tmp_path):
    # a file database: the in-memory test engine shares one connection between threads
    from parking_bot.db import create_session_factory

    engine = create_db_engine(f"sqlite:///{tmp_path / 'claims.db'}")
    ExportStore.ensure_schema(engine)
    store = ExportStore(create_session_factory(engine))
    for rid in range(1, 21):
        store.enqueue(rid, NOW)
    claimed: list[int] = []
    lock = threading.Lock()

    def claim():
        rows = store.claim_due(NOW, limit=20)
        with lock:
            claimed.extend(r.reservation_id for r in rows)

    threads = [threading.Thread(target=claim) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    engine.dispose()
    assert sorted(claimed) == list(range(1, 21))


def test_backoff_failed_and_still_retried(store):
    store.enqueue(1, NOW)
    store.claim_due(NOW)
    assert store.mark_failed(1, "unreachable", NOW, max_attempts=3, max_backoff_s=8) == "queued"
    assert store.get(1).next_attempt_at == NOW + timedelta(seconds=2)
    assert store.mark_failed(1, "unreachable", NOW, max_attempts=3, max_backoff_s=8) == "queued"
    assert store.get(1).next_attempt_at == NOW + timedelta(seconds=4)
    assert store.mark_failed(1, "x" * 400, NOW, max_attempts=3, max_backoff_s=8) == "failed"
    row = store.get(1)
    assert row.next_attempt_at == NOW + timedelta(seconds=8) and len(row.last_error) == 255
    assert [e.reservation_id for e in store.claim_due(NOW + timedelta(seconds=9))] == [1]
    assert store.mark_failed(99, "x", NOW, max_attempts=3) is None


def test_permanent_failure_is_failed_at_once(store):
    store.enqueue(1, NOW)
    status = store.mark_failed(1, "conflict", NOW, max_attempts=5, max_backoff_s=60, permanent=True)
    assert status == "failed" and store.get(1).next_attempt_at == NOW + timedelta(seconds=60)


def test_mark_written_is_cas_and_requeue_rules(store):
    store.enqueue(1, NOW)
    assert store.mark_written(1, "written", "mcp", NOW) is True
    assert store.mark_written(1, "duplicate", "mcp", NOW) is False  # already written
    row = store.get(1)
    assert (row.status, row.outcome, row.writer, row.attempts) == ("written", "written", "mcp", 1)
    assert store.requeue(1) is False  # written rows are never re-sent by an operator retry
    store.enqueue(2, NOW)
    assert store.mark_skipped(2, "reservation is cancelled", NOW) is True
    assert store.requeue(2) is True and store.get(2).status == "queued"


def test_views(store):
    assert store.oldest_queued_age(NOW) is None
    store.enqueue(1, NOW - timedelta(seconds=30))
    store.enqueue(2, NOW)
    store.mark_written(2, "written", "file", NOW)
    assert store.oldest_queued_age(NOW) == 30
    assert [e.reservation_id for e in store.list_recent(5)] == [2, 1]


def test_find_unexported_selects_only_human_approvals(store, service, repository, clock, engine):
    approved = reserve(repository, plate="AA-1").id
    approve(service, approved)
    rejected = reserve(repository, plate="AA-2").id
    approve(service, rejected, "reject")
    reserve(repository, plate="AA-3")  # pending
    queued = reserve(repository, plate="AA-4").id
    approve(service, queued)
    store.enqueue(queued, clock())
    seed_like = reserve(repository, plate="AA-5", thread=DEMO_THREAD_ID).id
    approve(service, seed_like)
    # a row approved without a decision time (how stage 1 seeds demo bookings)
    from parking_bot.db.models import Reservation
    from sqlalchemy import update

    no_decision = reserve(repository, plate="AA-6").id
    with engine.begin() as conn:
        conn.execute(
            update(Reservation)
            .where(Reservation.id == no_decision)
            .values(status=ReservationStatus.APPROVED)
        )
    assert store.find_unexported(clock() - timedelta(hours=1)) == [approved]
    assert store.find_unexported(clock() + timedelta(hours=1)) == []  # outside the lookback


def test_ensure_schema_is_idempotent_and_parallel_safe(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'p.db'}")
    errors = []

    def create():
        try:
            ExportStore.ensure_schema(engine)
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=create) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ExportStore.ensure_schema(engine)
    engine.dispose()
    assert errors == []
