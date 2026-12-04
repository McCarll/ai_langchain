from dataclasses import fields, replace
from datetime import datetime, timedelta

from parking_pipeline.trace import ReservationTrace, TraceReader
from tests.conftest import book, decide

T0 = datetime(2030, 1, 7, 10, 0)


def trace(**changes) -> ReservationTrace:
    base = ReservationTrace(
        7, "ab12cd34", "pending", T0, T0, None, None, None, None, None, None, None, None, None, 0,
        None,
    )  # fmt: skip
    return replace(base, **changes)


def test_stage_derivation():
    assert trace().stage == "awaiting_admin"
    assert trace(timed_out_at=T0).stage == "timed_out"
    assert trace(status="rejected").stage == "rejected"
    assert trace(status="approved").stage == "approved_recording"
    assert trace(status="approved", export_status="failed").stage == "approved_recording"
    assert trace(status="approved", export_status="written").stage == "recorded"
    assert trace(status="approved", export_status="skipped").stage == "unknown"
    assert trace(status="cancelled").stage == "unknown"


def test_durations_and_dict():
    done = trace(
        status="approved",
        decided_at=T0 + timedelta(seconds=30),
        exported_at=T0 + timedelta(seconds=32),
        export_status="written",
    )
    assert done.durations() == {
        "create_to_decide_s": 30.0,
        "decide_to_record_s": 2.0,
        "create_to_record_s": 32.0,
    }
    assert trace().durations()["create_to_record_s"] is None
    data = done.to_dict()
    assert data["stage"] == "recorded" and data["created_at"] == "2030-01-07T10:00:00"


def test_no_customer_data_in_the_trace():
    names = {f.name for f in fields(ReservationTrace)}
    assert not names & {"first_name", "last_name", "car_plate", "thread_id", "name", "plate"}


def test_reader_against_the_database(env):
    reader = TraceReader(env.runtime.service.repo.session_factory)
    reply = book(env)
    rid = reply.last_reservation_id
    assert reader.get(rid).stage == "awaiting_admin" and reader.get(999) is None
    assert reader.get(rid).thread_hash != env.customer(0).thread_id
    decide(env, rid)
    env.runtime.service.tick_extensions()
    current = reader.get(rid)
    assert current.stage == "recorded" and current.export_writer == "mcp"
    assert [t.reservation_id for t in reader.recent()] == [rid]
    assert reader.counts()["recorded"] == 1


def test_open_threads_lookback(env):
    reader = TraceReader(env.runtime.service.repo.session_factory)
    reply = book(env)
    decide(env, reply.last_reservation_id)
    now = env.runtime.clock()
    assert reader.open_threads(now, 1) == [(env.customer(0).thread_id, reply.last_reservation_id)]
    assert reader.open_threads(now + timedelta(hours=2), 1) == []  # outside the lookback
