from datetime import timedelta

from parking_admin.store import EscalationStore, backoff
from tests.fakes import FIXED_NOW, make_reservation

NOW = FIXED_NOW


def test_enqueue_is_idempotent_and_schema_creation_too(engine, store, repository):
    EscalationStore.ensure_schema(engine)  # second call is a no-op
    rid = make_reservation(repository).id
    assert store.enqueue(rid, "t1", NOW) is True
    assert store.enqueue(rid, "t1", NOW) is False
    assert store.counts() == {"queued": 1, "sent": 0, "failed": 0}
    assert store.get(rid).thread_id == "t1" and store.get(999) is None


def test_claim_mark_sent_and_failure_back_off(store, repository):
    a = make_reservation(repository, store).id
    b = make_reservation(repository, store, plate="CD-5678").id
    assert [e.reservation_id for e in store.claim_queued(NOW)] == [a, b]
    assert store.claim_queued(NOW) == []  # leased: a second worker gets nothing
    assert store.mark_sent(a, "console", "ext-1", NOW)
    assert not store.mark_sent(a, "console", "ext-1", NOW)  # CAS: only once
    assert store.mark_failed(b, "boom", NOW, max_attempts=2) == "queued"
    assert store.claim_queued(NOW) == []  # backing off
    later = NOW + backoff(1)
    assert [e.reservation_id for e in store.claim_queued(later)] == [b]
    assert store.mark_failed(b, "boom again", later, max_attempts=2) == "failed"
    assert store.get(b).last_error == "boom again" and store.get(b).attempts == 2
    assert store.counts() == {"queued": 0, "sent": 1, "failed": 1}
    much_later = later + backoff(2)
    assert [e.reservation_id for e in store.claim_queued(much_later)] == [b]  # still retried
    assert store.mark_failed(b, "boom 3", much_later, max_attempts=2, max_backoff_s=5) == "failed"
    assert store.get(b).attempts == 3
    assert store.mark_failed(a, "ignored", later, max_attempts=2) is None  # already sent
    assert store.mark_failed(999, "ignored", later, max_attempts=2) is None
    assert store.requeue(b) and store.get(b).status == "queued" and store.get(b).attempts == 0
    assert store.mark_sent(b, "console", None, much_later) and store.get(b).status == "sent"


def test_reminder_and_timeout_compare_and_set(store, repository):
    rid = make_reservation(repository, store).id
    store.mark_sent(rid, "console", None, NOW)
    assert store.list_for_reminder(NOW + timedelta(seconds=10), 300) == []
    due = NOW + timedelta(seconds=301)
    assert [e.reservation_id for e in store.list_for_reminder(due, 300)] == [rid]
    assert store.mark_reminded(rid, due) and not store.mark_reminded(rid, due)
    assert store.list_for_reminder(due, 300) == []
    late = NOW + timedelta(seconds=901)
    assert [e.reservation_id for e in store.list_timed_out_candidates(late, 900)] == [rid]
    assert store.mark_timed_out(rid, late) and not store.mark_timed_out(rid, late)
    assert store.list_timed_out_candidates(late, 900) == []


def test_backoff_is_capped():
    assert backoff(1) == timedelta(seconds=2)
    assert backoff(10) == timedelta(seconds=60)
    assert backoff(10_000, max_s=300) == timedelta(seconds=300)  # no overflow


def test_mark_failed_under_write_contention_never_raises_database_locked(tmp_path):
    # Regression: a deferred read-then-write transaction failed with "database is
    # locked" (SQLITE_BUSY_SNAPSHOT, no busy handler) when another connection
    # committed between the read and the write; mark_failed now uses BEGIN IMMEDIATE.
    import threading

    from parking_bot.db import create_db_engine, create_session_factory

    engine = create_db_engine(f"sqlite:///{tmp_path / 'contention.db'}")
    try:
        EscalationStore.ensure_schema(engine)
        store = EscalationStore(create_session_factory(engine))
        total = 240
        for rid in range(1, total + 1):
            store.enqueue(rid, f"t{rid}", FIXED_NOW)
        errors: list[BaseException] = []
        results: list[str | None] = []
        lock = threading.Lock()

        def sender():
            for rid in range(1, total + 1, 2):
                store.mark_sent(rid, "console", None, FIXED_NOW)

        def failer(start: int):
            for rid in range(start, total + 1, 4):
                try:
                    status = store.mark_failed(rid, "boom", FIXED_NOW, max_attempts=5)
                except Exception as exc:
                    with lock:
                        errors.append(exc)
                else:
                    with lock:
                        results.append(status)

        threads = [threading.Thread(target=sender)] + [
            threading.Thread(target=failer, args=(s,)) for s in (2, 4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        assert results == ["queued"] * (total // 2)
        assert store.counts()["sent"] == total // 2
    finally:
        engine.dispose()
