"""Load profiles: fixed counts (reproducible), sized for a wall-clock budget."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class Profile:
    name: str
    #: A1 chatbot in process / A2 over HTTP
    a1_sessions: int
    a1_turns: int
    a1_threads: int
    a2_sessions: int
    a2_clients: int
    #: B1/B2 decision races (3 racing callers per reservation), B3 admin agent
    b_reservations: int
    b_threads: int
    b3_reservations: int
    #: C1 in-process MCP, C2 real HTTP MCP server process, C3 outage
    c1_writes: int
    c1_workers: int
    c2_writes: int
    c2_workers: int
    c3_writes: int
    #: D1 end to end
    d1_customers: int
    d1_threads: int
    #: first samples of every series that are not counted (start-up effects)
    warmup: int = 5
    budget_s: float = 60.0

    def as_dict(self) -> dict:
        return asdict(self)


SMOKE = Profile(
    name="smoke",
    a1_sessions=8,
    a1_turns=6,
    a1_threads=8,
    a2_sessions=4,
    a2_clients=4,
    b_reservations=40,
    b_threads=8,
    b3_reservations=6,
    c1_writes=60,
    c1_workers=4,
    c2_writes=30,
    c2_workers=4,
    c3_writes=12,
    d1_customers=10,
    d1_threads=10,
    budget_s=45.0,
)
DEFAULT = Profile(
    name="default",
    a1_sessions=32,
    a1_turns=8,
    a1_threads=16,
    a2_sessions=16,
    a2_clients=8,
    b_reservations=200,
    b_threads=16,
    b3_reservations=20,
    c1_writes=300,
    c1_workers=8,
    c2_writes=150,
    c2_workers=8,
    c3_writes=40,
    d1_customers=50,
    d1_threads=25,
    budget_s=90.0,
)
FULL = Profile(
    name="full",
    a1_sessions=96,
    a1_turns=8,
    a1_threads=32,
    a2_sessions=48,
    a2_clients=16,
    b_reservations=600,
    b_threads=32,
    b3_reservations=40,
    c1_writes=1000,
    c1_workers=16,
    c2_writes=400,
    c2_workers=16,
    c3_writes=100,
    d1_customers=150,
    d1_threads=50,
    budget_s=600.0,
)
PROFILES = {p.name: p for p in (SMOKE, DEFAULT, FULL)}


def tiny(**changes: int) -> Profile:
    """A minimal profile for unit tests (2 threads, a handful of operations)."""
    base = Profile(
        name="tiny",
        a1_sessions=3,
        a1_turns=6,
        a1_threads=2,
        a2_sessions=2,
        a2_clients=2,
        b_reservations=3,
        b_threads=2,
        b3_reservations=2,
        c1_writes=3,
        c1_workers=2,
        c2_writes=3,
        c2_workers=2,
        c3_writes=4,
        d1_customers=3,
        d1_threads=2,
        warmup=0,
    )
    return Profile(**{**base.as_dict(), **changes})
