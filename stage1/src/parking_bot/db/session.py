"""Engine / session creation and idempotent schema + seed initialisation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

from sqlalchemy import Engine, create_engine, delete, event, select, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from parking_bot.db.models import Base, Price, Reservation, ReservationStatus

logger = logging.getLogger(__name__)

#: Execution option read by the SQLite ``begin`` hook: ``"IMMEDIATE"`` takes the
#: database write lock at BEGIN, which serialises check-then-insert transactions.
SQLITE_BEGIN_OPTION = "sqlite_begin"
_SQLITE_BEGIN_MODES = {"DEFERRED", "IMMEDIATE", "EXCLUSIVE"}
#: Seconds a writer waits for the SQLite lock before ``database is locked``.
SQLITE_BUSY_TIMEOUT_S = 30


def create_db_engine(database_url: str, *, echo: bool = False) -> Engine:
    """Create an engine; in-memory SQLite gets a shared static pool for tests."""
    kwargs: dict = {"echo": echo}
    if database_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False, "timeout": SQLITE_BUSY_TIMEOUT_S}
        if database_url in {"sqlite://", "sqlite:///:memory:"}:
            kwargs["poolclass"] = StaticPool
    engine = create_engine(database_url, **kwargs)

    if engine.dialect.name == "sqlite":
        # pysqlite's implicit transaction handling never emits BEGIN IMMEDIATE, so we
        # take over: autocommit at the driver level, explicit BEGIN from SQLAlchemy.
        # (Recipe from the SQLAlchemy SQLite dialect docs, "Serializable isolation".)

        @event.listens_for(engine, "connect")
        def _on_connect(dbapi_connection, _record) -> None:
            dbapi_connection.isolation_level = None
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        @event.listens_for(engine, "begin")
        def _on_begin(conn) -> None:
            mode = str(conn.get_execution_options().get(SQLITE_BEGIN_OPTION, "DEFERRED"))
            if mode.upper() not in _SQLITE_BEGIN_MODES:
                raise ValueError(f"invalid {SQLITE_BEGIN_OPTION} mode {mode!r}")
            conn.exec_driver_sql(f"BEGIN {mode.upper()}")

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def _split_sql(script: str) -> list[str]:
    """Split a seed script into statements.

    Limitation (fine for our hand-written seed): ``--`` comments must be on their own
    line and string literals must not contain ``;``.
    """
    lines = [ln for ln in script.splitlines() if not ln.strip().startswith("--")]
    return [stmt.strip() for stmt in "\n".join(lines).split(";") if stmt.strip()]


@dataclass(frozen=True, slots=True)
class DemoReservation:
    """A fictional customer's booking, placed relative to the car park's local 'today'."""

    id: int
    first_name: str
    last_name: str
    car_plate: str
    space_id: str
    day_offset: int
    start_hour: int
    end_day_offset: int
    end_hour: int
    status: ReservationStatus


#: Demo bookings of other customers. All EV bays are busy tomorrow so the demo shows
#: "no EV space free" for tomorrow but free bays right now.
DEMO_RESERVATIONS: tuple[DemoReservation, ...] = (
    DemoReservation(
        1, "Anna", "Novak", "NB-4821", "G-EV1", 1, 9, 1, 17, ReservationStatus.APPROVED
    ),
    DemoReservation(
        2, "Peter", "Lindqvist", "NB-7730", "G-EV2", 1, 8, 1, 18, ReservationStatus.APPROVED
    ),
    DemoReservation(
        3, "Maria", "Rossi", "KR-77104", "G-EV3", 1, 10, 1, 14, ReservationStatus.PENDING
    ),
    DemoReservation(
        4, "Jonas", "Becker", "HB-1290", "G-EV4", 1, 7, 1, 20, ReservationStatus.APPROVED
    ),
    DemoReservation(
        5, "Sofia", "Garcia", "MX-3307", "B1-01", 2, 9, 4, 18, ReservationStatus.APPROVED
    ),
    DemoReservation(
        6, "Liam", "Murphy", "DL-6642", "G-D1", -3, 9, -3, 12, ReservationStatus.REJECTED
    ),
)
DEMO_THREAD_ID = "seed"


def refresh_demo_reservations(engine: Engine, today: date) -> int:
    """(Re)place the demo bookings relative to ``today`` (local date of the car park).

    Runs on every start so the demo never goes stale; only rows owned by the
    ``seed`` thread are touched, real reservations are kept.
    """

    def at(offset: int, hour: int) -> datetime:
        return datetime.combine(today + timedelta(days=offset), time(hour))

    with Session(engine) as session, session.begin():
        session.execute(delete(Reservation).where(Reservation.thread_id == DEMO_THREAD_ID))
        session.flush()
        for demo in DEMO_RESERVATIONS:
            session.add(
                Reservation(
                    id=demo.id,
                    first_name=demo.first_name,
                    last_name=demo.last_name,
                    car_plate=demo.car_plate,
                    space_id=demo.space_id,
                    start=at(demo.day_offset, demo.start_hour),
                    end=at(demo.end_day_offset, demo.end_hour),
                    status=demo.status,
                    thread_id=DEMO_THREAD_ID,
                )
            )
    return len(DEMO_RESERVATIONS)


def init_db(
    engine: Engine, seed_sql_path: Path | None = None, *, demo_today: date | None = None
) -> bool:
    """Create tables, load reference seed data once and optionally refresh demo bookings.

    Reference data (prices, hours, spaces) is applied only to an empty database so
    that later changes made by an administrator are not overwritten on restart.
    Returns ``True`` when reference seed data was applied during this call.
    """
    Base.metadata.create_all(engine)
    applied = False
    if seed_sql_path is not None:
        with Session(engine) as session:
            already_seeded = session.scalar(select(Price).limit(1)) is not None
        if already_seeded:
            logger.info("Database already seeded; skipping %s", seed_sql_path.name)
        else:
            statements = _split_sql(seed_sql_path.read_text(encoding="utf-8"))
            with engine.begin() as conn:
                for statement in statements:
                    conn.execute(text(statement))
            logger.info("Applied %d seed statements from %s", len(statements), seed_sql_path.name)
            applied = True
    if demo_today is not None:
        refresh_demo_reservations(engine, demo_today)
    return applied
