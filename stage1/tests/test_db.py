import subprocess
import sys
import threading
from datetime import date, datetime, time, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import text

from parking_bot.db import (
    NewReservation,
    NoSpaceAvailableError,
    ParkingRepository,
    ReservationLimitError,
    ReservationRejectedError,
    SpaceType,
    create_session_factory,
    init_db,
)
from parking_bot.db.session import (
    DEMO_RESERVATIONS,
    _split_sql,
    ensure_columns,
    refresh_demo_reservations,
)
from tests.conftest import SEED_SQL

DAY = datetime(2030, 1, 8)  # Tuesday


def _booking(space_type=SpaceType.EV, start_h=10, end_h=12, plate="AB-1234"):
    return NewReservation(
        "John", "Smith", plate, DAY.replace(hour=start_h), DAY.replace(hour=end_h), space_type
    )


def test_init_db_is_idempotent(engine_factory):
    engine = engine_factory()
    assert init_db(engine, SEED_SQL) is True
    assert init_db(engine, SEED_SQL) is False
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM spaces")).scalar() == 31
        assert conn.execute(text("SELECT count(*) FROM prices")).scalar() == 3
        assert conn.execute(text("SELECT count(*) FROM reservations")).scalar() == 0
        # enums are stored by value, keeping seed.sql human readable
        assert conn.execute(text("SELECT type FROM spaces WHERE id='G-EV1'")).scalar() == "ev"


def test_split_sql_drops_comments_and_empty_statements():
    script = "-- header\nINSERT INTO a VALUES (1);\n\n  -- note\nINSERT INTO b VALUES (2);\n;\n"
    assert _split_sql(script) == ["INSERT INTO a VALUES (1)", "INSERT INTO b VALUES (2)"]
    assert _split_sql("-- only a comment\n") == []


def test_tariffs_are_decimal_and_hours(repository: ParkingRepository):
    tariffs = {t.space_type: t for t in repository.get_tariffs()}
    assert tariffs["standard"].hourly == Decimal("3.50")
    assert isinstance(tariffs["ev"].daily, Decimal) and tariffs["ev"].daily == Decimal("36.00")
    hours = repository.get_working_hours()
    assert len(hours) == 7
    assert hours[6].day_name == "Sunday"
    assert hours[6].open_time == time(8, 0)
    assert repository.is_open_at(DAY.replace(hour=7))
    assert not repository.is_open_at(DAY.replace(hour=5))
    # opening and closing minutes are inclusive
    assert repository.is_open_at(DAY.replace(hour=6)) and repository.is_open_at(
        DAY.replace(hour=23)
    )
    assert not repository.is_open_at(DAY.replace(hour=23, minute=1))


def test_count_available_excludes_out_of_service_and_overlaps(repository):
    counts = repository.count_available(DAY.replace(hour=10), DAY.replace(hour=12))
    assert counts == {"standard": 23, "ev": 4, "disabled": 3}  # B1-12 is out of service
    repository.create_reservation(_booking(), "t1")
    assert repository.count_available(DAY.replace(hour=11), DAY.replace(hour=13))["ev"] == 3
    # adjacent periods do not overlap
    assert repository.count_available(DAY.replace(hour=12), DAY.replace(hour=14))["ev"] == 4


def test_create_reservation_raises_when_full(repository):
    for i in range(4):
        repository.create_reservation(_booking(plate=f"EV-{i}000"), f"t{i}")
    with pytest.raises(NoSpaceAvailableError):
        repository.create_reservation(_booking(), "t9")
    # touching periods (end == next start) are both allowed
    repository.create_reservation(_booking(start_h=12, end_h=14), "t9")


def test_reservations_are_isolated_per_thread(repository):
    mine = repository.create_reservation(_booking(), "mine")
    repository.create_reservation(_booking(plate="ZZ-9999"), "other")
    rows = repository.list_reservations_for_thread("mine")
    assert [r.id for r in rows] == [mine.id]
    assert rows[0].status == "pending"
    assert repository.list_reservations_for_thread("seed-nobody") == []


def test_active_reservation_limit_per_thread(repository):
    now = DAY.replace(hour=6)
    for hour in (8, 10):
        repository.create_reservation(
            _booking(SpaceType.STANDARD, hour, hour + 1), "t", max_active_per_thread=2, now=now
        )
    assert repository.count_active_for_thread("t", now) == 2
    with pytest.raises(ReservationLimitError) as excinfo:
        repository.create_reservation(
            _booking(SpaceType.STANDARD, 14, 15), "t", max_active_per_thread=2, now=now
        )
    assert isinstance(excinfo.value, ReservationRejectedError)
    # bookings that already ended no longer count
    later = DAY.replace(hour=11, minute=30)
    assert repository.count_active_for_thread("t", later) == 0


def test_count_available_rejects_invalid_period(repository):
    with pytest.raises(ValueError):
        repository.count_available(DAY, DAY - timedelta(hours=1))


def test_demo_reservations_follow_the_local_date(engine_factory):
    engine = engine_factory()
    today = date(2030, 1, 7)
    init_db(engine, SEED_SQL, demo_today=today)
    repo = ParkingRepository(create_session_factory(engine))
    tomorrow = datetime.combine(today + timedelta(days=1), time())
    assert repo.count_available(tomorrow.replace(hour=11), tomorrow.replace(hour=13))["ev"] == 0
    now = datetime.combine(today, time(11))
    assert repo.count_available(now, now + timedelta(hours=1))["ev"] == 4

    # a later start moves the demo bookings, keeps real ones, and never duplicates
    mine = repo.create_reservation(_booking(SpaceType.STANDARD), "user")
    refresh_demo_reservations(engine, today + timedelta(days=30))
    later = datetime.combine(today + timedelta(days=31), time(11))
    assert repo.count_available(later, later + timedelta(hours=1))["ev"] == 0
    assert repo.count_available(tomorrow.replace(hour=11), tomorrow.replace(hour=13))["ev"] == 4
    with engine.connect() as conn:
        count = conn.execute(text("SELECT count(*) FROM reservations")).scalar()
    assert count == len(DEMO_RESERVATIONS) + 1
    assert repo.list_reservations_for_thread("user")[0].id == mine.id


def _overlapping_pairs(rows):
    return [
        (a.id, b.id)
        for i, a in enumerate(rows)
        for b in rows[i + 1 :]
        if a.space_id == b.space_id and a.start < b.end and b.start < a.end
    ]


@pytest.mark.parametrize("shared_engine", [True, False], ids=["threads", "processes-like"])
def test_concurrent_bookings_never_double_book(tmp_path, engine_factory, shared_engine):
    """Regression: SELECT-free-space + INSERT used to race and book one bay 6 times.

    ``processes-like`` gives every worker its own engine (separate connection pools),
    which is what several bot processes on one SQLite file look like.
    """
    url = f"sqlite:///{tmp_path / 'race.db'}"
    init_db(engine_factory(url), SEED_SQL)
    workers = 8
    shared = ParkingRepository(create_session_factory(engine_factory(url)))
    repos = [
        shared if shared_engine else ParkingRepository(create_session_factory(engine_factory(url)))
        for _ in range(workers)
    ]
    barrier = threading.Barrier(workers)
    booked, rejected, errors = [], [], []

    def book(index: int) -> None:
        barrier.wait()
        try:
            record = repos[index].create_reservation(
                _booking(SpaceType.DISABLED, plate=f"RC-{index}00"), f"t{index}"
            )
            booked.append(record.space_id)
        except NoSpaceAvailableError:
            rejected.append(index)
        except Exception as exc:  # pragma: no cover - would be a regression
            errors.append(exc)

    threads = [threading.Thread(target=book, args=(i,)) for i in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert sorted(booked) == ["G-D1", "G-D2", "G-D3"]  # 3 accessible bays exist
    assert len(rejected) == workers - 3
    rows = [r for i in range(workers) for r in shared.list_reservations_for_thread(f"t{i}")]
    assert _overlapping_pairs(rows) == []


# --------------------------------------------------------------- schema upgrades
_DECISION_COLUMNS = ("decided_at", "decided_by", "decision_reason", "user_notified_at")


def test_ensure_columns_upgrades_old_schema(tmp_path, engine_factory):
    """A database created before stage 2 gains the decision columns in place."""
    engine = engine_factory(f"sqlite:///{tmp_path / 'old.db'}")
    init_db(engine, SEED_SQL)
    with engine.begin() as conn:  # turn it into a pre-stage-2 database with one booking
        for column in _DECISION_COLUMNS:
            conn.execute(text(f"ALTER TABLE reservations DROP COLUMN {column}"))
        conn.execute(
            text(
                "INSERT INTO reservations (first_name, last_name, car_plate, space_id, start,"
                " \"end\", status, thread_id) VALUES ('Old', 'Row', 'OL-1234', 'B1-01',"
                " '2030-01-08 09:00:00', '2030-01-08 10:00:00', 'pending', 'old')"
            )
        )
    assert sorted(ensure_columns(engine)) == sorted(f"reservations.{c}" for c in _DECISION_COLUMNS)
    assert ensure_columns(engine) == []  # idempotent
    init_db(engine, SEED_SQL)
    repo = ParkingRepository(create_session_factory(engine))
    (record,) = repo.list_reservations_for_thread("old")
    assert record.first_name == "Old" and record.decided_at is None and record.reason is None


def test_file_databases_use_wal_journal(tmp_path, engine_factory):
    engine = engine_factory(f"sqlite:///{tmp_path / 'wal.db'}")
    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA journal_mode")).scalar() == "wal"
        assert conn.execute(text("PRAGMA busy_timeout")).scalar() == 30_000
    memory = engine_factory()
    with memory.connect() as conn:
        assert conn.execute(text("PRAGMA journal_mode")).scalar() == "memory"


def test_record_carries_creation_time_from_the_app_clock(repository):
    now = datetime(2030, 1, 7, 10, 0)
    record = repository.create_reservation(_booking(), "t-clock", now=now)
    assert record.created_at == now and record.decided_by is None
    assert repository.session_factory is not None


_INIT_IN_CHILD = """
import sys
from pathlib import Path
from parking_bot.db import create_db_engine, init_db
engine = create_db_engine("sqlite:///" + sys.argv[1])
try:
    print("seeded" if init_db(engine, Path(sys.argv[2])) else "skipped")
finally:
    engine.dispose()
"""


@pytest.mark.parametrize("run", range(2))
def test_parallel_cold_start_of_one_database_file(tmp_path, engine_factory, run):
    """Regression: several processes creating the same fresh file at once (compose
    starts the ingest job, the admin API and the chat together) used to fail with
    "database is locked" in CREATE TABLE, or could apply the seed twice."""
    path = tmp_path / f"shared{run}.db"
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _INIT_IN_CHILD, str(path), str(SEED_SQL)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(6)
    ]
    results = [proc.communicate(timeout=60) for proc in procs]
    assert all(proc.returncode == 0 for proc in procs), [err[-300:] for _, err in results]
    outcomes = sorted(out.strip() for out, _ in results)
    assert outcomes == ["seeded"] + ["skipped"] * 5  # exactly one process seeded
    repo = ParkingRepository(create_session_factory(engine_factory(f"sqlite:///{path}")))
    assert repo.get_tariff(SpaceType.EV) is not None
