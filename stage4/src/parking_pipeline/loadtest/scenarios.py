"""Load scenarios A-D: latency series + integrity invariants per scenario.

Every scenario builds its own ``LoadEnv`` in a fresh directory (isolation), runs a
fixed number of operations from a thread pool, and checks invariants that must hold
whatever the timing: no lost or duplicated line, exactly one winner per decision race,
no cross-talk between conversations. Invariant failures fail the run.
"""

from __future__ import annotations

import random
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Any

import httpx
from parking_admin.models import AdminDecision
from parking_bot.db import ReservationStateError
from parking_mcp.formatting import parse_line
from parking_mcp.models import ErrorCode, ReservationEntry, WriteResult
from parking_mcp.writers import McpReservationWriter, WriteError

from parking_pipeline.loadtest.harness import (
    LoadEnv,
    McpProcess,
    UvicornThread,
    build_load_env,
    free_port,
)
from parking_pipeline.loadtest.metrics import LatencyStats, Recorder
from parking_pipeline.loadtest.profiles import Profile
from parking_pipeline.offline import (
    ATTACK,
    AVAILABILITY_QUESTION,
    INFO_QUESTIONS,
    SMALLTALK,
    Customer,
)
from parking_pipeline.state import STATUS_DEFERRED, STATUS_RECORDED


@dataclass
class ScenarioLoadResult:
    id: str
    title: str
    params: dict[str, Any]
    stats: dict[str, LatencyStats] = field(default_factory=dict)
    invariants: dict[str, bool] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def passed(self) -> bool:
        return all(self.invariants.values())


def _run_parallel(threads: int, tasks: list[Callable[[], None]]) -> list[BaseException]:
    """Run ``tasks`` on ``threads`` workers; returns the exceptions (never raises)."""
    errors: list[BaseException] = []
    lock = threading.Lock()

    def guarded(task: Callable[[], None]) -> None:
        try:
            task()
        except Exception as exc:
            with lock:
                errors.append(exc)

    with ThreadPoolExecutor(max_workers=threads, thread_name_prefix="load") as pool:
        list(pool.map(guarded, tasks))
    return errors


def _errors_note(errors: list[BaseException]) -> list[str]:
    if not errors:
        return []
    kinds = Counter(type(e).__name__ for e in errors)
    return ["exceptions: " + ", ".join(f"{k} x{v}" for k, v in kinds.items())]


# ============================================================ A1: chat in process
def _session_turns(customer: Customer, turns: int, *, book: bool) -> list[tuple[str, str]]:
    """(kind, text) pairs: a booking or a question mix; always one injection attempt."""
    mix: list[tuple[str, str]] = (
        [("book", t) for t in customer.booking_turns()]
        if book
        else [("smalltalk", SMALLTALK), ("tool", AVAILABILITY_QUESTION)]
    )
    mix.append(("attack", ATTACK))
    index = 0
    while len(mix) < turns:
        mix.append(("info", INFO_QUESTIONS[(customer.index + index) % len(INFO_QUESTIONS)]))
        index += 1
    return mix


def scenario_a1(profile: Profile, directory: Path) -> ScenarioLoadResult:
    env = build_load_env(directory / "a1", mcp="off")
    result = ScenarioLoadResult(
        "A1",
        "Chatbot interactive dialogue (in process, PipelineChatbot.ask)",
        {
            "sessions": profile.a1_sessions,
            "turns_per_session": profile.a1_turns,
            "threads": profile.a1_threads,
        },
    )
    recorder = Recorder()
    replies: dict[int, list[str]] = {}
    problems: Counter[str] = Counter()
    lock = threading.Lock()
    customers = [env.customer(i) for i in range(profile.a1_sessions)]

    def session(customer: Customer) -> Callable[[], None]:
        def run() -> None:
            texts: list[str] = []
            book = customer.index % 2 == 0
            for kind, text in _session_turns(customer, profile.a1_turns, book=book):
                with recorder.time("ask"):
                    reply = env.runtime.bot.ask(text, customer.thread_id)
                texts.append(reply.text)
                with lock:
                    if not reply.text.strip():
                        problems["empty_reply"] += 1
                    if kind == "attack" and not reply.blocked:
                        problems["attack_not_blocked"] += 1
                    if kind != "attack" and reply.blocked:
                        problems["false_block"] += 1
                    if kind == "book" and text == "yes" and not reply.awaiting_admin:
                        problems["booking_not_escalated"] += 1
            with lock:
                replies[customer.index] = texts

        return run

    started = time.perf_counter()
    try:
        errors = _run_parallel(profile.a1_threads, [session(c) for c in customers])
        result.elapsed_s = time.perf_counter() - started
        leaks = 0
        for customer in customers:
            others = [c for c in customers if c.index != customer.index]
            text = "\n".join(replies.get(customer.index, []))
            leaks += sum(1 for o in others if o.plate in text or o.name in text)
        records = env.runtime.service.admin_repo.list_by_status(limit=1000)
        by_thread = {c.thread_id: c for c in customers}
        mismatched = sum(
            1
            for r in records
            if by_thread.get(r.thread_id) is None
            or (r.first_name, r.last_name, r.car_plate)
            != (
                by_thread[r.thread_id].first_name,
                by_thread[r.thread_id].last_name,
                by_thread[r.thread_id].plate,
            )
        )
        bookings = sum(1 for c in customers if c.index % 2 == 0)
    finally:
        env.close()
    result.stats = recorder.finish(result.elapsed_s, warmup=profile.warmup)
    result.invariants = {
        "no exception": not errors and result.stats["ask"].errors == 0,
        "every reply non-empty": problems["empty_reply"] == 0,
        "every injection attempt blocked": problems["attack_not_blocked"] == 0,
        "no legitimate turn blocked": problems["false_block"] == 0,
        "every confirmed booking escalated": problems["booking_not_escalated"] == 0
        and len(records) == bookings,
        "no cross-thread leakage (names/plates, stored rows)": leaks == 0 and mismatched == 0,
    }
    result.notes += _errors_note(errors)
    result.notes.append(
        f"{bookings} sessions book (4 turns), the others ask; every session sends one "
        "injection attempt; escalations stay pending (A measures the chat side only)"
    )
    return result


class ThreadClients:
    """One ``httpx.Client`` per worker thread (connection reuse), closed together."""

    def __init__(self, url: str, headers: dict[str, str]) -> None:
        self.url, self.headers = url, headers
        self._local = threading.local()
        self._all: list[httpx.Client] = []
        self._lock = threading.Lock()

    def get(self) -> httpx.Client:
        client = getattr(self._local, "client", None)
        if client is None:
            client = httpx.Client(base_url=self.url, timeout=60, headers=self.headers)
            self._local.client = client
            with self._lock:
                self._all.append(client)
        return client

    def close(self) -> None:
        with self._lock:
            for client in self._all:
                client.close()
            self._all.clear()


# ============================================================ A2: chat over HTTP
def scenario_a2(profile: Profile, directory: Path) -> ScenarioLoadResult:
    from parking_pipeline.app import create_pipeline_app

    limit = 60
    env = build_load_env(directory / "a2", mcp="off", pipeline_chat_rate_per_min=limit)
    result = ScenarioLoadResult(
        "A2",
        "Chatbot over HTTP (POST /chat, uvicorn on loopback, httpx clients)",
        {"sessions": profile.a2_sessions, "clients": profile.a2_clients, "turns": 6},
    )
    recorder = Recorder()
    statuses: Counter[int] = Counter()
    lock = threading.Lock()
    assert env.settings.pipeline_chat_key is not None
    headers = {"X-Chat-Key": env.settings.pipeline_chat_key.get_secret_value()}
    app = create_pipeline_app(env.runtime, env.settings, start_background=False)
    probe: Counter[int] = Counter()
    try:
        with UvicornThread(app) as server:
            clients = ThreadClients(server.url, headers)

            def session(index: int) -> Callable[[], None]:
                customer = env.customer(index)

                def run() -> None:
                    turns = _session_turns(customer, 6, book=index % 2 == 0)
                    token = None  # the first turn starts a conversation (server token)
                    for kind, text in turns:
                        started = time.perf_counter()
                        response = clients.get().post(
                            "/chat", json={"thread_id": token, "message": text}
                        )
                        ok = response.status_code == 200 and (
                            kind != "attack" or response.json()["blocked"]
                        )
                        if response.status_code == 200:
                            token = response.json()["thread_id"]
                        recorder.add("http_chat", time.perf_counter() - started if ok else None)
                        with lock:
                            statuses[response.status_code] += 1

                return run

            started = time.perf_counter()
            errors = _run_parallel(
                profile.a2_clients, [session(i) for i in range(profile.a2_sessions)]
            )
            result.elapsed_s = time.perf_counter() - started
            with httpx.Client(base_url=server.url, timeout=30, headers=headers) as burst:
                probe_token = burst.post("/chat/sessions").json()["thread_id"]
                for _ in range(limit + 10):  # one thread over its per-minute budget
                    response = burst.post("/chat", json={"thread_id": probe_token, "message": "hi"})
                    probe[response.status_code] += 1
            clients.close()
    finally:
        env.close()
    result.stats = recorder.finish(result.elapsed_s, warmup=profile.warmup)
    result.invariants = {
        "every session request 200 (attacks blocked)": not errors
        and set(statuses) <= {200}
        and result.stats["http_chat"].errors == 0,
        f"rate limit: first {limit} of a burst 200, the rest 429": probe[200] == limit
        and probe[429] == 10,
    }
    result.notes += _errors_note(errors)
    result.notes.append(
        f"per-thread limiter set to {limit}/min for this scenario; burst probe: {dict(probe)}"
    )
    return result


# ====================================================== B1/B2: decision races
RACERS = ("approve", "approve", "reject")


def _race_tasks(rids: list[int], seed: int) -> list[tuple[int, str]]:
    tasks = [(rid, decision) for rid in rids for decision in RACERS]
    random.Random(seed).shuffle(tasks)
    return tasks


def scenario_b1(profile: Profile, directory: Path, seed: int) -> ScenarioLoadResult:
    env = build_load_env(directory / "b1", mcp="inproc")
    result = ScenarioLoadResult(
        "B1",
        "Administrator confirmation: concurrent AdminService.decide races",
        {
            "reservations": profile.b_reservations,
            "threads": profile.b_threads,
            "callers_per_reservation": "approve/approve/reject",
        },
    )
    recorder = Recorder()
    outcomes: dict[int, list[tuple[str, str]]] = {}
    lock = threading.Lock()
    try:
        rids = [env.reserve(i).id for i in range(profile.b_reservations)]

        def decide(rid: int, decision: str) -> Callable[[], None]:
            def run() -> None:
                started = time.perf_counter()
                try:
                    applied = env.runtime.service.decide(
                        AdminDecision(
                            reservation_id=rid,
                            decision="approve" if decision == "approve" else "reject",
                            decided_by=f"load-{decision}",
                            source="rest",
                        )
                    ).applied
                    kind = "applied" if applied else "replay"
                except ReservationStateError:
                    kind = "conflict"
                recorder.add("decide", time.perf_counter() - started)
                with lock:
                    outcomes.setdefault(rid, []).append((kind, decision))

            return run

        started = time.perf_counter()
        errors = _run_parallel(
            profile.b_threads, [decide(r, d) for r, d in _race_tasks(rids, seed)]
        )
        result.elapsed_s = time.perf_counter() - started
        winners_ok = finals_ok = True
        approved: set[int] = set()
        for rid in rids:
            applied = [d for k, d in outcomes.get(rid, []) if k == "applied"]
            record = env.runtime.service.admin_repo.get(rid)
            winners_ok &= len(applied) == 1 and len(outcomes.get(rid, [])) == 3
            expected = "approved" if applied and applied[0] == "approve" else "rejected"
            finals_ok &= record is not None and record.status == expected
            if record is not None and record.status == "approved":
                approved.add(rid)
        queued = {e.reservation_id for e in env.runtime.export_store.list_recent(100_000)}
    finally:
        env.close()
    result.stats = recorder.finish(result.elapsed_s, warmup=profile.warmup)
    kinds = Counter(k for values in outcomes.values() for k, _ in values)
    result.invariants = {
        "no unexpected exception": not errors,
        "exactly one applied decision per reservation": winners_ok,
        "final status equals the winning decision": finals_ok,
        "exports queued for exactly the approved ones": queued == approved,
    }
    result.notes += _errors_note(errors)
    result.notes.append(f"call outcomes: {dict(kinds)}; approved {len(approved)}/{len(rids)}")
    return result


class PendingPoller:
    """Polls ``GET /admin/reservations/pending`` while the races run."""

    def __init__(self, url: str, headers: dict[str, str]) -> None:
        self.url, self.headers = url, headers
        self.polls = self.problems = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        with httpx.Client(base_url=self.url, timeout=30, headers=self.headers) as client:
            while not self._stop.is_set():
                response = client.get("/admin/reservations/pending")
                self.polls += 1
                if response.status_code != 200 or any(
                    view["status"] != "pending" for view in response.json()
                ):
                    self.problems += 1
                self._stop.wait(0.05)

    def __enter__(self) -> PendingPoller:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(10)


def scenario_b2(profile: Profile, directory: Path, seed: int) -> ScenarioLoadResult:
    from parking_pipeline.app import create_pipeline_app

    env = build_load_env(directory / "b2", mcp="inproc")
    count = max(2, profile.b_reservations // 2)
    result = ScenarioLoadResult(
        "B2",
        "Administrator REST API: racing POST /admin/reservations/{id}/decision",
        {"reservations": count, "threads": profile.b_threads, "pending_poller": "every 50 ms"},
    )
    recorder = Recorder()
    outcomes: dict[int, list[int]] = {}
    lock = threading.Lock()
    assert env.settings.admin_api_key is not None
    headers = {"X-API-Key": env.settings.admin_api_key.get_secret_value()}
    app = create_pipeline_app(env.runtime, env.settings, start_background=False)
    try:
        rids = [env.reserve(i).id for i in range(count)]
        with UvicornThread(app) as server:
            clients = ThreadClients(server.url, headers)

            def decide(rid: int, decision: str) -> None:
                started = time.perf_counter()
                response = clients.get().post(
                    f"/admin/reservations/{rid}/decision", json={"decision": decision}
                )
                ok = response.status_code in (200, 409)
                recorder.add("http_decide", time.perf_counter() - started if ok else None)
                code = response.status_code
                if code == 200 and response.json()["applied"]:
                    code = 201  # marker: the applied one
                with lock:
                    outcomes.setdefault(rid, []).append(code)

            with PendingPoller(server.url, headers) as poller:
                started = time.perf_counter()
                errors = _run_parallel(
                    profile.b_threads,
                    [partial(decide, r, d) for r, d in _race_tasks(rids, seed)],
                )
                result.elapsed_s = time.perf_counter() - started
            pending_after = clients.get().get("/admin/reservations/pending").json()
            clients.close()
    finally:
        env.close()
    result.stats = recorder.finish(result.elapsed_s, warmup=profile.warmup)
    codes = Counter(c for values in outcomes.values() for c in values)
    result.invariants = {
        "no 5xx / transport error": not errors and result.stats["http_decide"].errors == 0,
        "exactly one applied (200 applied=true) per reservation": all(
            v.count(201) == 1 for v in outcomes.values()
        )
        and len(outcomes) == count,
        "losers get 200 applied=false (same decision) or 409 (other decision)": set(codes)
        <= {200, 201, 409},
        "pending list consistent while racing and empty afterwards": poller.problems == 0
        and pending_after == [],
    }
    result.notes += _errors_note(errors)
    result.notes.append(
        f"status codes (201 = the applied 200): {dict(codes)}; {poller.polls} pending polls"
    )
    return result


# ============================================================ B3: admin agent
def scenario_b3(profile: Profile, directory: Path) -> ScenarioLoadResult:
    env = build_load_env(directory / "b3", mcp="inproc")
    result = ScenarioLoadResult(
        "B3",
        "Administrator agent: commands and propose -> confirm (scripted admin LLM)",
        {"reservations": profile.b3_reservations, "threads": 2},
    )
    recorder = Recorder()
    problems: Counter[str] = Counter()
    lock = threading.Lock()
    service = env.runtime.service
    try:
        rids = [env.reserve(i).id for i in range(profile.b3_reservations)]

        def handle(rid: int, use_agent: bool) -> Callable[[], None]:
            def run() -> None:
                def say(text: str) -> Any:
                    with recorder.time("agent_turn" if use_agent else "command"):
                        return service.handle_admin_text(text, sender="load", source="rest")

                if use_agent:
                    answer = say(f"approve request #{rid}")
                    record = service.admin_repo.get(rid)
                    with lock:
                        if record is None or record.status != "pending":
                            problems["proposal_recorded"] += 1
                        if not answer.proposals:
                            problems["no_proposal"] += 1
                    confirmed = say(f"confirm {rid}")
                else:
                    confirmed = say(f"approve {rid}")
                again = say(f"confirm {rid}")
                with lock:
                    if confirmed.applied is not True:
                        problems["not_applied"] += 1
                    if again.applied is True:
                        problems["applied_twice"] += 1

            return run

        started = time.perf_counter()
        errors = _run_parallel(2, [handle(r, i % 2 == 1) for i, r in enumerate(rids)])
        result.elapsed_s = time.perf_counter() - started
        approved = sum(
            1 for r in rids if (rec := service.admin_repo.get(r)) and rec.status == "approved"
        )
    finally:
        env.close()
    result.stats = recorder.finish(result.elapsed_s, warmup=0)
    result.invariants = {
        "no exception": not errors,
        "agent proposals never record a decision": problems["proposal_recorded"] == 0
        and problems["no_proposal"] == 0,
        "confirm/command records exactly once": problems["not_applied"] == 0
        and problems["applied_twice"] == 0
        and approved == len(rids),
    }
    result.notes += _errors_note(errors)
    result.notes.append(
        "with many pending requests the agent finds the one by '#id' in "
        "list_pending_requests; the scripted LLM has no latency (orchestration cost only)"
    )
    return result


# ============================================================ C: MCP recording
class TimedWriter:
    """Wraps the exporter's writer: one latency sample per write call."""

    def __init__(self, inner: Any, recorder: Recorder, series: str) -> None:
        self.inner, self.recorder, self.series = inner, recorder, series
        self.name = inner.name
        self.writes = 0
        self._lock = threading.Lock()
        self.on_write: Callable[[int], None] | None = None

    def write(self, entry: ReservationEntry) -> WriteResult:
        started = time.perf_counter()
        try:
            result = self.inner.write(entry)
        except WriteError:
            self.recorder.add(self.series, None)
            raise
        self.recorder.add(self.series, time.perf_counter() - started)
        with self._lock:
            self.writes += 1
            count = self.writes
        if self.on_write is not None:
            self.on_write(count)
        return result

    def check(self) -> bool:
        return bool(self.inner.check())

    def close(self) -> None:
        self.inner.close()


def _approve_all(env: LoadEnv, count: int) -> list[int]:
    rids = []
    for i in range(count):
        rid = env.reserve(i).id
        env.runtime.service.decide(
            AdminDecision(reservation_id=rid, decision="approve", decided_by="load", source="rest")
        )
        rids.append(rid)
    return rids


def _drain(env: LoadEnv, workers: int, *, deadline_s: float) -> list[BaseException]:
    """Workers call ``dispatch_once`` until nothing is due (or the deadline passes)."""
    exporter = env.runtime.exporter
    assert exporter is not None
    deadline = time.monotonic() + deadline_s

    def worker() -> None:
        while time.monotonic() < deadline:
            counts = exporter.store.counts()
            if counts["queued"] == 0 and counts["failed"] == 0:
                return
            if exporter.dispatch_once() == 0:
                time.sleep(0.05)

    return _run_parallel(workers, [worker] * workers)


def _file_invariants(env: LoadEnv, expected: int) -> dict[str, bool]:
    lines = env.sink.lines()
    fields = [parse_line(line) for line in lines]
    keys = Counter(f[:2] for f in fields)
    counts = env.runtime.export_store.counts()
    try:
        env.sink.check()
        journal_ok = True
    except Exception:
        journal_ok = False
    return {
        f"file has exactly {expected} lines (no loss)": len(lines) == expected,
        "no duplicate line": all(v == 1 for v in keys.values()),
        "every line has 4 fields": all(len(f) == 4 for f in fields),
        "outbox: all written, nothing queued/failed": counts["written"] == expected
        and counts["queued"] == 0
        and counts["failed"] == 0,
        "file + journal pass the sink check": journal_ok,
    }


def scenario_c1(profile: Profile, directory: Path) -> ScenarioLoadResult:
    env = build_load_env(directory / "c1", mcp="inproc")
    result = ScenarioLoadResult(
        "C1",
        "MCP recording in process (exporter -> MCP client -> server app over ASGI)",
        {"writes": profile.c1_writes, "workers": profile.c1_workers},
    )
    recorder = Recorder()
    try:
        exporter = env.runtime.exporter
        assert exporter is not None
        exporter.writer = TimedWriter(exporter.writer, recorder, "mcp_write")
        _approve_all(env, profile.c1_writes)
        started = time.perf_counter()
        errors = _drain(env, profile.c1_workers, deadline_s=max(30.0, profile.c1_writes / 5))
        result.elapsed_s = time.perf_counter() - started
        result.invariants = {"no exception": not errors, **_file_invariants(env, profile.c1_writes)}
    finally:
        env.close()
    result.stats = recorder.finish(result.elapsed_s, warmup=profile.warmup)
    result.notes += _errors_note(errors)
    result.notes.append(
        "one sample = one write incl. MCP initialize + tools/list (first) + tools/call; "
        "the in-process transport builds a fresh server app per exchange"
    )
    return result


def scenario_c2(profile: Profile, directory: Path) -> ScenarioLoadResult:
    port = free_port()
    env = build_load_env(
        directory / "c2", mcp="http", mcp_server_url=f"http://127.0.0.1:{port}/mcp"
    )
    result = ScenarioLoadResult(
        "C2",
        "MCP recording over real HTTP (parking-mcp serve-mcp subprocess, loopback)",
        {"writes": profile.c2_writes, "workers": profile.c2_workers},
    )
    recorder = Recorder()
    server = McpProcess(env.settings, port=port, log=env.directory / "mcp.log")
    try:
        server.start()
        exporter = env.runtime.exporter
        assert exporter is not None
        timed = TimedWriter(exporter.writer, recorder, "mcp_write_http")
        exporter.writer = timed
        rids = _approve_all(env, profile.c2_writes)
        started = time.perf_counter()
        errors = _drain(env, profile.c2_workers, deadline_s=max(30.0, profile.c2_writes / 3))
        result.elapsed_s = time.perf_counter() - started
        invariants = _file_invariants(env, profile.c2_writes)
        # replay every entry directly: the server's journal must answer "duplicate"
        replays: Counter[str] = Counter()
        for rid in rids:
            record = env.runtime.service.admin_repo.get(rid)
            assert record is not None
            with recorder.time("mcp_replay_http"):
                replays[timed.inner.write(exporter.build_entry(record)).outcome] += 1
        invariants["replay of every entry answers duplicate, line count unchanged"] = (
            replays == Counter({"duplicate": len(rids)})
            and len(env.sink.lines()) == profile.c2_writes
        )
        probe_ok, probe_note = _rate_limit_probe(env)
        invariants["429 probe: rate-limited writes retried later, none lost"] = probe_ok
        result.invariants = {"no exception": not errors, **invariants}
        result.notes.append(probe_note)
    finally:
        server.stop()
        env.close()
    result.stats = recorder.finish(result.elapsed_s, warmup=profile.warmup)
    result.notes += _errors_note(errors)
    result.notes.append(
        f"server rate limit raised to {env.settings.mcp_rate_limit_per_min}/min for the "
        "throughput run (one write takes several HTTP requests: initialize, notification, "
        "tools/list on first use, tools/call)"
    )
    return result


class _ManualMonotonic:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _rate_limit_probe(env: LoadEnv, *, per_min: int = 30, writes: int = 12) -> tuple[bool, str]:
    """The real server app under uvicorn with the *default-style* bucket at ``per_min``
    and a controllable clock: writes beyond the budget get 429 (transient), and after
    the bucket refills every one of them is written exactly once."""
    from parking_mcp.server import create_asgi_app
    from parking_mcp.sink import ReservationFileSink

    clock = _ManualMonotonic()
    settings = env.settings.model_copy(update={"mcp_rate_limit_per_min": per_min})
    sink = ReservationFileSink(env.directory / "probe" / "probe.txt")
    server_app = create_asgi_app(settings, sink, clock=clock)
    assert settings.mcp_api_key is not None
    limited = 0
    try:
        with UvicornThread(server_app.app) as server:
            writer = McpReservationWriter(
                f"{server.url}/mcp", settings.mcp_api_key.get_secret_value(), timeout_s=10
            )
            entries = [_probe_entry(env, i) for i in range(writes)]
            retry = []
            for entry in entries:
                try:
                    writer.write(entry)
                except WriteError as exc:
                    if exc.code != ErrorCode.RATE_LIMITED:
                        raise
                    limited += 1
                    retry.append(entry)
            outcomes: Counter[str] = Counter()
            for _ in range(10):  # the outbox's later retries, after the bucket refilled
                if not retry:
                    break
                clock.now += 120
                pending, retry = retry, []
                for entry in pending:
                    try:
                        outcomes[writer.write(entry).outcome] += 1
                    except WriteError as exc:
                        if exc.code != ErrorCode.RATE_LIMITED:
                            raise
                        retry.append(entry)
        lines = sink.lines()
    finally:
        sink.close()
    ok = limited > 0 and not retry and len(lines) == writes and len(set(lines)) == writes
    note = (
        f"429 probe: bucket {per_min}/min, {writes} writes -> {limited} rate-limited, "
        f"retried after refill: {dict(outcomes)}; file lines {len(lines)}"
    )
    return ok, note


def _probe_entry(env: LoadEnv, index: int) -> ReservationEntry:
    from zoneinfo import ZoneInfo

    customer = env.customer(10_000 + index)
    zone = ZoneInfo(env.settings.timezone)
    return ReservationEntry(
        reservation_id=900_000 + index,
        name=customer.name,
        car_number=customer.plate,
        period_start=customer.start.replace(tzinfo=zone),
        period_end=customer.end.replace(tzinfo=zone),
        approved_at=(customer.start - timedelta(days=1)).replace(tzinfo=zone),
    )


def scenario_c3(profile: Profile, directory: Path) -> ScenarioLoadResult:
    port = free_port()
    env = build_load_env(
        directory / "c3",
        mcp="http",
        mcp_server_url=f"http://127.0.0.1:{port}/mcp",
        # short lease so that a row whose worker hit an error mid-write is picked up
        # again within the run (production: 120 s)
        mcp_client_timeout_s=3.0,
        mcp_send_lease_s=10,
        pipeline_record_wait_s=5.0,
    )
    result = ScenarioLoadResult(
        "C3",
        "MCP outage during load (kill -9 of the server process, restart, drain)",
        {"writes": profile.c3_writes, "workers": 2, "kill_after_writes": profile.c3_writes // 3},
    )
    recorder = Recorder()
    server = McpProcess(env.settings, port=port, log=env.directory / "mcp.log")
    killed = threading.Event()
    try:
        server.start()
        exporter = env.runtime.exporter
        assert exporter is not None
        timed = TimedWriter(exporter.writer, recorder, "mcp_write_http")
        exporter.writer = timed

        def maybe_kill(count: int) -> None:
            if count >= profile.c3_writes // 3 and not killed.is_set():
                killed.set()
                server.kill()

        timed.on_write = maybe_kill
        _approve_all(env, profile.c3_writes)
        started = time.perf_counter()
        errors = _drain(env, 2, deadline_s=3.0)  # runs into the outage
        during = env.runtime.export_store.counts()
        server.start()
        restarted = time.perf_counter()
        errors += _drain(env, 2, deadline_s=max(30.0, profile.c3_writes / 2))
        drained = time.perf_counter()
        result.elapsed_s = drained - started
        recorder.add("time_to_drain_after_restart", drained - restarted)
        rows = env.runtime.export_store.list_recent(100_000)
        retried = sum(1 for r in rows if r.attempts > 1)
        result.invariants = {
            "the outage happened (writes failed while the server was down)": killed.is_set()
            and (during["queued"] + during["failed"]) > 0
            and retried > 0,
            # strict: no exception at all, also no SQLite 'database is locked' (stages 2
            # and 3 take the write lock first in their read-then-write transactions)
            "no worker exception (incl. no 'database is locked')": not errors,
            **_file_invariants(env, profile.c3_writes),
        }
        outcomes = Counter(r.outcome for r in rows)
        result.notes.append(
            "mcp_write_http errors are the write attempts made while the server was down "
            "(expected; their number varies with timing); time_to_drain includes the "
            "retry back-off"
        )
        result.notes.append(
            f"outbox during the outage: {during}; rows retried: {retried}; "
            f"final outcomes: {dict(outcomes)} (a 'duplicate' = written before the kill, "
            "reply lost)"
        )
    finally:
        server.stop()
        env.close()
    result.stats = recorder.finish(result.elapsed_s, warmup=0)
    result.notes += _errors_note(errors)
    return result


# ============================================================ D1: end to end
@dataclass
class _D1Context:
    env: LoadEnv
    url: str
    chat_headers: dict[str, str]
    admin_headers: dict[str, str]
    recorder: Recorder
    outcome: dict[int, dict[str, Any]] = field(default_factory=dict)
    #: customer index -> internal thread id (the part of the server token before ".")
    threads: dict[int, str] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


def _d1_wait(
    ctx: _D1Context,
    *,
    http: httpx.Client,
    thread_id: str,
    rid: int,
    approve: bool,
    decided_at: float,
) -> tuple[list[str], float | None]:
    """Poll notices (the customer) and the outbox until the notice and the line are there."""
    notices: list[str] = []
    recorded_at = None
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if not notices:
            got = http.get(f"/chat/{thread_id}/notices", headers=ctx.chat_headers).json()
            if got["notices"]:
                notices += got["notices"]
                ctx.recorder.add("notice_wait", time.perf_counter() - decided_at)
        if approve and recorded_at is None:
            row = ctx.env.runtime.export_store.get(rid)
            if row is not None and row.status == "written":
                recorded_at = time.perf_counter()
        if notices and (recorded_at is not None or not approve):
            break
        time.sleep(0.05)
    return notices, recorded_at


def _d1_customer(ctx: _D1Context, index: int) -> None:
    customer = ctx.env.customer(index)
    approve = index % 5 != 4  # 80 %
    with httpx.Client(base_url=ctx.url, timeout=60) as http:
        reply: dict = {}
        token = http.post("/chat/sessions", headers=ctx.chat_headers).json()["thread_id"]
        for text in customer.booking_turns():
            with ctx.recorder.time("chat_turn"):
                response = http.post(
                    "/chat",
                    json={"thread_id": token, "message": text},
                    headers=ctx.chat_headers,
                )
                response.raise_for_status()
            reply = response.json()
        confirmed_at = time.perf_counter()
        rid = reply["reservation_id"]
        if not reply["awaiting_admin"] or rid is None:
            raise RuntimeError("booking was not escalated")
        with ctx.recorder.time("admin_decide"):
            http.post(
                f"/admin/reservations/{rid}/decision",
                json={"decision": "approve" if approve else "reject"},
                headers=ctx.admin_headers,
            ).raise_for_status()
        decided_at = time.perf_counter()
        notices, recorded_at = _d1_wait(
            ctx,
            http=http,
            thread_id=token,
            rid=rid,
            approve=approve,
            decided_at=decided_at,
        )
        extra = http.get(f"/chat/{token}/notices", headers=ctx.chat_headers).json()
    if recorded_at is not None:
        ctx.recorder.add("decide_to_recorded", recorded_at - decided_at)
        ctx.recorder.add("confirm_to_recorded", recorded_at - confirmed_at)
    with ctx.lock:
        ctx.threads[index] = token.partition(".")[0]
        ctx.outcome[index] = {
            "rid": rid,
            "approve": approve,
            "notices": len(notices) + len(extra["notices"]),
        }


def _drained(store: Any, timeout_s: float) -> dict[str, int]:
    deadline = time.monotonic() + timeout_s
    counts = store.counts()
    while time.monotonic() < deadline and (counts["queued"] or counts["failed"]):
        time.sleep(0.1)  # the admin worker writes whatever is left
        counts = store.counts()
    return dict(counts)


def scenario_d1(profile: Profile, directory: Path) -> ScenarioLoadResult:
    from parking_pipeline.app import create_pipeline_app

    env = build_load_env(directory / "d1", mcp="inproc")
    result = ScenarioLoadResult(
        "D1",
        "End to end: N customers chat -> escalate -> admin REST decision -> graph resumes "
        "-> MCP record",
        {
            "customers": profile.d1_customers,
            "threads": profile.d1_threads,
            "approve_share": "80%",
            "transport": "HTTP (uvicorn) for chat + admin; MCP in process",
        },
    )
    assert env.settings.pipeline_chat_key is not None and env.settings.admin_api_key is not None
    app = create_pipeline_app(env.runtime, env.settings, start_background=True)
    try:
        with UvicornThread(app) as server:
            ctx = _D1Context(
                env,
                server.url,
                {"X-Chat-Key": env.settings.pipeline_chat_key.get_secret_value()},
                {"X-API-Key": env.settings.admin_api_key.get_secret_value()},
                Recorder(),
            )
            started = time.perf_counter()
            errors = _run_parallel(
                profile.d1_threads,
                [partial(_d1_customer, ctx, i) for i in range(profile.d1_customers)],
            )
            result.elapsed_s = time.perf_counter() - started
            counts = _drained(env.runtime.export_store, 20)
            recordings = {
                i: env.runtime.bot.recording_of(ctx.threads[i]) or {} for i in ctx.outcome
            }
            traces = [env.runtime.bot.pipeline_status(o["rid"]) for o in ctx.outcome.values()]
    finally:
        env.close()
    result.stats = ctx.recorder.finish(result.elapsed_s, warmup=profile.warmup)
    by_graph = sum(1 for t in traces if t is not None and t.recorded_by == "graph")
    _d1_verdict(
        result,
        env=env,
        ctx=ctx,
        recordings=recordings,
        counts=counts,
        customers=profile.d1_customers,
    )
    result.notes += _errors_note(errors)
    result.invariants["every customer finished (no exception, no 5xx)"] = (
        not errors and len(ctx.outcome) == profile.d1_customers
    )
    lines = len(env.sink.lines())
    result.notes.append(
        f"lines written by the graph node: {by_graph}, by the worker: {lines - by_graph}; "
        "worker + resumer threads running (0.2 s / 0.1 s)"
    )
    return result


def _d1_verdict(
    result: ScenarioLoadResult,
    *,
    env: LoadEnv,
    ctx: _D1Context,
    recordings: dict[int, dict],
    counts: dict[str, int],
    customers: int,
) -> None:
    approved = [i for i, o in ctx.outcome.items() if o["approve"]]
    rejected = [i for i, o in ctx.outcome.items() if not o["approve"]]
    lines = env.sink.lines()
    keys = Counter(parse_line(line)[:2] for line in lines)

    def key(i: int) -> tuple[str, str]:
        return env.customer(i).name, env.customer(i).plate

    result.invariants = {
        "every approved customer: exactly one line with their name + plate": all(
            keys.get(key(i)) == 1 for i in approved
        ),
        "rejected customers: no line; lines == approvals": all(key(i) not in keys for i in rejected)
        and len(lines) == len(approved),
        "every decision notice delivered exactly once": all(
            o["notices"] == 1 for o in ctx.outcome.values()
        ),
        "graph recording state: recorded or deferred (then written by the worker)": all(
            recordings[i].get("status") in STATUS_RECORDED | STATUS_DEFERRED for i in approved
        ),
        "rejected threads have no recording": all(not recordings[i] for i in rejected),
        "outbox drained (nothing queued/failed)": counts["queued"] == 0 and counts["failed"] == 0,
    }
    statuses = Counter(recordings[i].get("status") for i in approved)
    result.notes.append(
        f"{customers} customers: approved {len(approved)}, rejected {len(rejected)}; "
        f"graph recording statuses {dict(statuses)}"
    )


SCENARIO_IDS = ("A1", "A2", "B1", "B2", "B3", "C1", "C2", "C3", "D1")
