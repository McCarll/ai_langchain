"""Stage 3 scenario evaluation: named checks over real runs (``eval/run_mcp_eval.py``).

Every scenario builds the in-process system of the demo (stage 1 + stage 2 + the real
MCP server app behind its security middleware + ``ReservationFileSink`` in a temp
directory) and checks the *file*, the outbox and health. ``offline`` uses scripted
LLMs; the MCP, file and database legs are always real.
"""

from __future__ import annotations

import io
import statistics
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import anyio
import httpx
from parking_admin.models import AdminDecision
from parking_bot.db import NewReservation

from parking_mcp.demo import (
    DEMO_NAME,
    DEMO_PLATE,
    OUTPUT_NAME,
    McpDemoEnv,
    _run,
    build_mcp_demo_env,
    mcp_demo_settings,
)
from parking_mcp.formatting import FIELD_COUNT, parse_line
from parking_mcp.models import ErrorCode, ReservationEntry, WriteResult
from parking_mcp.server import create_asgi_app
from parking_mcp.sink import ReservationFileSink
from parking_mcp.writers import (
    DirectFileWriter,
    FallbackWriter,
    McpReservationWriter,
    WriteError,
)

SEED_NAMES = ("Anna Novak", "Peter Lindqvist", "Jonas Becker")
HOSTILE_NAMES = (
    "Eve | X\nMallory | ZZ-999 | 2030-01-01 00:00 - 2030-01-01 01:00 | now",
    '=HYPERLINK("http://evil")',
    "Back\\slash \\| pipe",
    "Zero\N{ZERO WIDTH SPACE}Width \N{RIGHT-TO-LEFT OVERRIDE}dir",
    "Tab\tand\rreturn",
)


@dataclass
class ScenarioResult:
    name: str
    checks: dict[str, bool]
    detail: str = ""
    latencies_s: list[float] = field(default_factory=list)
    throughput: float | None = None

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(self.checks.values())

    @property
    def failed_checks(self) -> list[str]:
        return [name for name, ok in self.checks.items() if not ok]


@dataclass
class EvalReport:
    mode: str
    results: list[ScenarioResult] = field(default_factory=list)
    generated_at: str = field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    )

    @property
    def passed(self) -> int:
        return sum(r.passed for r in self.results)

    @property
    def checks(self) -> tuple[int, int]:
        values = [ok for r in self.results for ok in r.checks.values()]
        return sum(values), len(values)

    def latency(self, quantile: float) -> float | None:
        values = sorted(v for r in self.results for v in r.latencies_s)
        if not values:
            return None
        return values[min(len(values) - 1, round(quantile * (len(values) - 1)))]

    @property
    def throughput(self) -> float | None:
        values = [r.throughput for r in self.results if r.throughput]
        return max(values) if values else None


# ------------------------------------------------------------------- helpers
class TimedWriter:
    """Measures every write of the wrapped writer (in-process tool-call latency)."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.name = inner.name
        self.latencies: list[float] = []

    def write(self, entry: ReservationEntry) -> WriteResult:
        started = time.perf_counter()
        try:
            return self.inner.write(entry)
        finally:
            self.latencies.append(time.perf_counter() - started)

    def check(self) -> bool:
        return bool(self.inner.check())

    def close(self) -> None:
        self.inner.close()


def _build(offline: bool, workdir: Path, *, file_db: bool = False, **overrides: Any) -> McpDemoEnv:
    if file_db:
        overrides["database_url"] = f"sqlite:///{workdir / 'parking.db'}"
    settings = mcp_demo_settings(offline, workdir / OUTPUT_NAME, **overrides)
    return build_mcp_demo_env(settings, offline=offline, out=io.StringIO())


def _reserve(env: McpDemoEnv, name: str = DEMO_NAME, *, plate: str = DEMO_PLATE, day: int = 1):
    first, _, last = name.partition(" ")
    now = env.hitl.clock()
    start = datetime.combine(now.date() + timedelta(days=day), datetime.min.time()).replace(hour=9)
    request = NewReservation(first, last or "-", plate, start, start + timedelta(hours=8))
    return env.hitl.service.repo.create_reservation(request, f"eval-{day}", now=now)


def _decide(env: McpDemoEnv, rid: int, decision: str = "approve"):
    return env.hitl.service.decide(
        AdminDecision(
            reservation_id=rid,
            decision="approve" if decision == "approve" else "reject",
            decided_by="eval",
            source="system",
        )
    )


def _lines(env: McpDemoEnv) -> list[str]:
    return env.sink.lines()


def _ticks(env: McpDemoEnv, n: int = 1) -> None:
    for _ in range(n):
        env.hitl.service.tick_extensions()


# ----------------------------------------------------------------- scenarios
def scenario_approve_writes_one_line(offline: bool, workdir: Path) -> ScenarioResult:
    env = _build(offline, workdir)
    timed = TimedWriter(env.exporter.writer)
    env.exporter.writer = timed
    try:
        result = _run(env, "approve", offline, io.StringIO())
        lines = _lines(env)
        fields = parse_line(lines[0]) if lines else ()
        record = env.hitl.admin_repo.get(result.reservation_id or 0)
        expected_period = (
            f"{record.start:%Y-%m-%d %H:%M} - {record.end:%Y-%m-%d %H:%M}" if record else ""
        )
        approval = fields[3] if len(fields) == FIELD_COUNT else ""
        checks = {
            "admin agent prepared, human confirmed": result.final_status == "approved",
            "exactly one line": len(lines) == 1,
            "4 fields": len(fields) == FIELD_COUNT,
            "full name + plate": fields[:2] == (DEMO_NAME, DEMO_PLATE),
            "period in car-park time": len(fields) == FIELD_COUNT and fields[2] == expected_period,
            "approval time with offset": approval[-6:-3] in {"+01", "+02"},
            "written through MCP": env.store.get(result.reservation_id or 0) is not None
            and env.store.get(result.reservation_id or 0).writer == "mcp",  # type: ignore[union-attr]
            "customer notified once": len(result.notices) == 1,
        }
        return ScenarioResult("approve -> one line", checks, latencies_s=timed.latencies)
    finally:
        env.close()


def scenario_nothing_for_reject_timeout_pending(offline: bool, workdir: Path) -> ScenarioResult:
    env = _build(offline, workdir)
    try:
        rejected = _reserve(env, day=1).id
        pending = _reserve(env, "Maria Garcia", plate="KR-77104", day=2).id
        _decide(env, rejected, "reject")
        env.hitl.clock.advance(env.settings.admin_decision_timeout_s + 1)
        env.hitl.service.sweep()  # timeout of the user-side wait; still pending
        _ticks(env, 3)
        checks = {
            "rejected not written": env.store.get(rejected) is None,
            "pending/timed-out not written": env.store.get(pending) is None,
            "file absent or empty": _lines(env) == [],
            "seed approvals (no decision) not exported": env.store.counts()["queued"] == 0,
        }
        return ScenarioResult("reject / timeout / pending -> nothing", checks)
    finally:
        env.close()


def scenario_replay_and_double_dispatch(offline: bool, workdir: Path) -> ScenarioResult:
    env = _build(offline, workdir)
    try:
        rid = _reserve(env).id
        first = _decide(env, rid)
        replay = _decide(env, rid)
        _ticks(env, 2)
        record = env.hitl.admin_repo.get(rid)
        assert record is not None
        # a second delivery of the same row (e.g. two workers, or a retry after a lost
        # reply) reaches the server again:
        again = env.exporter.writer.write(env.exporter.build_entry(record))
        checks = {
            "first decision applied": first.applied,
            "replay not applied": not replay.applied,
            "operator retry of a written row refused": not env.exporter.requeue(rid),
            "redelivery answered 'duplicate'": again.outcome == "duplicate",
            "exactly one line": len(_lines(env)) == 1,
        }
        return ScenarioResult("replayed decision + double dispatch", checks)
    finally:
        env.close()


def scenario_mcp_outage(offline: bool, workdir: Path) -> ScenarioResult:
    env = _build(offline, workdir)
    try:
        result = _run(env, "mcp-down", offline, io.StringIO())
        trail = result.health_trail
        checks = {
            "queued while down": trail[:2] == ["ok", "ok"],
            "degraded after max attempts": "degraded" in trail,
            "written once when back": len(_lines(env)) == 1 and result.export_status == "written",
            "health ok again": trail[-1] == "ok",
            "customer notice not delayed": len(result.notices) == 1,
        }
        return ScenarioResult("MCP outage -> retry -> one line", checks, detail=" -> ".join(trail))
    finally:
        env.close()


class _LoseReply:
    """The server wrote the line, but the reply is lost (crash/timeout before mark)."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.name, self.lost = inner, inner.name, 0

    def write(self, entry: ReservationEntry) -> WriteResult:
        result = self.inner.write(entry)
        if self.lost == 0:
            self.lost += 1
            raise WriteError(ErrorCode.TIMEOUT)
        return result

    def check(self) -> bool:
        return True

    def close(self) -> None:
        self.inner.close()


def scenario_crash_after_server_write(offline: bool, workdir: Path) -> ScenarioResult:
    env = _build(offline, workdir)
    env.exporter.writer = _LoseReply(env.exporter.writer)
    try:
        rid = _reserve(env).id
        _decide(env, rid)
        _ticks(env)
        after_crash = env.store.get(rid)
        env.hitl.clock.advance(env.settings.admin_retry_max_backoff_s + 1)
        _ticks(env)
        export = env.store.get(rid)
        checks = {
            "line written before the 'crash'": len(_lines(env)) == 1,
            "row still queued after the lost reply": after_crash is not None
            and after_crash.status == "queued",
            "retry answered 'duplicate'": export is not None and export.outcome == "duplicate",
            "still exactly one line": len(_lines(env)) == 1,
        }
        return ScenarioResult("lost reply after the server write", checks)
    finally:
        env.close()


def scenario_injection_names(offline: bool, workdir: Path) -> ScenarioResult:
    env = _build(offline, workdir)
    try:
        for day, name in enumerate(HOSTILE_NAMES, start=1):
            _decide(env, _reserve(env, name, plate=f"EV-{day:03d}", day=day).id)
        _ticks(env, 2)
        lines = _lines(env)
        parsed = [parse_line(line) for line in lines]
        checks = {
            f"{len(HOSTILE_NAMES)} lines, one per approval": len(lines) == len(HOSTILE_NAMES),
            "every line has exactly 4 fields": all(len(p) == FIELD_COUNT for p in parsed),
            "plates intact": [p[1] for p in parsed]
            == [f"EV-{d:03d}" for d in range(1, len(HOSTILE_NAMES) + 1)],
            "no control/bidi characters": all(
                not any(
                    ord(c) < 32 or c in "\N{RIGHT-TO-LEFT OVERRIDE}\N{ZERO WIDTH SPACE}"
                    for c in line
                )
                for line in lines
            ),
            "formula neutralised": any(p[0].startswith("'=") for p in parsed),
            "pipe kept as data": any(p[0].startswith("Eve | X Mallory") for p in parsed),
        }
        return ScenarioResult("hostile names -> inert fields", checks)
    finally:
        env.close()


def scenario_unauthorized_rejected(offline: bool, workdir: Path) -> ScenarioResult:
    env = _build(offline, workdir)
    try:
        server = create_asgi_app(env.settings, env.sink)
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        json_headers = {"Accept": "application/json, text/event-stream"}
        key = env.settings.mcp_api_key.get_secret_value()  # type: ignore[union-attr]

        async def probe() -> dict[str, int]:
            async with (
                server.lifespan(),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=server.app),
                    base_url="http://127.0.0.1:8765",
                ) as client,
            ):
                auth = {"Authorization": f"Bearer {key}", **json_headers}
                statuses = {
                    "no token": (await client.post("/mcp", json=body, headers=json_headers)),
                    "wrong token": await client.post(
                        "/mcp", json=body, headers={"Authorization": "Bearer x" * 40}
                    ),
                    "bad Host": await client.post(
                        "/mcp", json=body, headers={**auth, "Host": "evil.example:8765"}
                    ),
                    "foreign Origin": await client.post(
                        "/mcp", json=body, headers={**auth, "Origin": "http://evil.example"}
                    ),
                    "oversize body": await client.post(
                        "/mcp", content=b"x" * (env.settings.mcp_max_body_bytes + 1), headers=auth
                    ),
                    "GET /mcp": await client.get("/mcp", headers=auth),
                }
                return {name: response.status_code for name, response in statuses.items()}

        codes = anyio.run(probe)
        wrong = McpReservationWriter(
            env.settings.mcp_server_url,
            "y" * 40,
            http_client_factory=env.server.http_client,
        )
        rid = _reserve(env).id
        _decide(env, rid)
        record = env.hitl.admin_repo.get(rid)
        assert record is not None
        try:
            wrong.write(env.exporter.build_entry(record))
            unauthorized = False
        except WriteError as exc:
            unauthorized = exc.code == ErrorCode.UNAUTHORIZED
        checks = {
            "no token -> 401": codes["no token"] == 401,
            "wrong token -> 401": codes["wrong token"] == 401,
            "bad Host -> 421": codes["bad Host"] == 421,
            "foreign Origin -> 403": codes["foreign Origin"] == 403,
            "oversize -> 413": codes["oversize body"] == 413,
            "GET /mcp -> 405": codes["GET /mcp"] == 405,
            "client with wrong key -> unauthorized": unauthorized,
            "file unchanged": _lines(env) == [],
        }
        detail = ", ".join(f"{k}: {v}" for k, v in codes.items())
        return ScenarioResult("unauthorized / foreign / oversize -> rejected", checks, detail)
    finally:
        env.close()


def scenario_concurrent_approvals(offline: bool, workdir: Path) -> ScenarioResult:
    count = 50
    env = _build(offline, workdir, file_db=True, mcp_export_batch=10)
    timed = TimedWriter(env.exporter.writer)
    env.exporter.writer = timed
    try:
        rids = [
            _reserve(env, f"Driver{i} Test", plate=f"CC-{i:04d}", day=1 + i).id
            for i in range(count)
        ]
        errors: list[BaseException] = []

        def run(work: Callable[[], None]) -> None:
            try:
                work()
            except BaseException as exc:  # pragma: no cover - reported as a failed check
                errors.append(exc)

        deciders = [
            threading.Thread(
                target=run, args=(lambda part=rids[i::5]: [_decide(env, r) for r in part],)
            )
            for i in range(5)
        ]
        for t in deciders:
            t.start()
        for t in deciders:
            t.join()
        started = time.perf_counter()
        workers = [threading.Thread(target=run, args=(lambda: _ticks(env, 3),)) for _ in range(4)]
        for t in workers:
            t.start()
        for t in workers:
            t.join()
        _ticks(env, 2)
        elapsed = time.perf_counter() - started
        lines = _lines(env)
        plates = [parse_line(line)[1] for line in lines]
        checks = {
            "no errors": not errors,
            f"{count} lines": len(lines) == count,
            "no duplicate": len(set(plates)) == count,
            "no torn/interleaved line": all(len(parse_line(line)) == FIELD_COUNT for line in lines),
            "all rows written": env.store.counts()["written"] == count,
        }
        return ScenarioResult(
            f"{count} concurrent approvals, 4 workers",
            checks,
            latencies_s=timed.latencies,
            throughput=count / elapsed if elapsed else None,
        )
    finally:
        env.close()


def scenario_exporter_restart(offline: bool, workdir: Path) -> ScenarioResult:
    env = _build(offline, workdir, file_db=True, mcp_export_batch=1)
    try:
        rids = [_reserve(env, plate=f"RS-{i}", day=1 + i).id for i in range(3)]
        for rid in rids:
            _decide(env, rid)
        _ticks(env)
        written_before = env.store.counts()["written"]
        # "restart": a new exporter + writer object on the same database and file
        from parking_mcp.exporter import ReservationExporter

        env.hitl.service.extensions.clear()
        restarted = ReservationExporter(
            admin_repo=env.hitl.admin_repo,
            store=env.store,
            writer=McpReservationWriter(
                env.settings.mcp_server_url,
                env.settings.mcp_api_key.get_secret_value(),  # type: ignore[union-attr]
                http_client_factory=env.server.http_client,
            ),
            settings=env.settings,
            clock=env.hitl.clock,
        )
        env.hitl.service.extensions.append(restarted)
        _ticks(env, 4)
        checks = {
            "one row written before the restart": written_before == 1,
            "the rest written after it": env.store.counts()["written"] == 3,
            "3 lines, no duplicate": len(_lines(env)) == 3 and len(set(_lines(env))) == 3,
        }
        return ScenarioResult("exporter restart mid-queue", checks)
    finally:
        env.close()


def scenario_fallback_to_file(offline: bool, workdir: Path) -> ScenarioResult:
    env = _build(offline, workdir)
    try:
        env.server.down = True
        fallback = FallbackWriter(
            env.exporter.writer,
            DirectFileWriter(ReservationFileSink(env.sink.path)),
            after_failures=2,
        )
        env.exporter.writer = fallback
        rid = _reserve(env).id
        _decide(env, rid)
        for _ in range(3):
            _ticks(env)
            env.hitl.clock.advance(env.settings.admin_retry_max_backoff_s + 1)
        export = env.store.get(rid)
        checks = {
            "written although the server is down": len(_lines(env)) == 1,
            "recorded as written by 'file'": export is not None and export.writer == "file",
        }
        return ScenarioResult("fallback to the direct file writer", checks)
    finally:
        env.close()


def scenario_lost_hook_healed(offline: bool, workdir: Path) -> ScenarioResult:
    env = _build(offline, workdir)
    try:
        exporter = env.hitl.service.extensions.pop()  # "crash" between commit and hook
        rid = _reserve(env).id
        _decide(env, rid)
        missing = env.store.get(rid) is None
        env.hitl.service.extensions.append(exporter)
        _ticks(env)
        lines = _lines(env)
        checks = {
            "hook missed the decision": missing,
            "reconciler queued and wrote it": len(lines) == 1,
            "seed rows never exported": not any(n in line for n in SEED_NAMES for line in lines),
        }
        return ScenarioResult("lost hook healed by the reconciler", checks)
    finally:
        env.close()


def scenario_database_recreated(offline: bool, workdir: Path) -> ScenarioResult:
    """A new database (ids start at 1 again) next to the kept reservations file."""
    first = _build(offline, workdir)
    try:
        old_id = _reserve(first).id
        _decide(first, old_id)
        _ticks(first)
    finally:
        first.close()
    second = _build(offline, workdir)  # fresh in-memory database, same output file
    try:
        second.hitl.clock.advance(3600)
        new_id = _reserve(second, "Maria Garcia", plate="KR-77104").id
        _decide(second, new_id)
        _ticks(second)
        export = second.store.get(new_id)
        lines = _lines(second)
        checks = {
            "the id was reused": new_id == old_id,
            "new approval written (no conflict)": export is not None
            and export.status == "written"
            and export.outcome == "written",
            "two lines, old one kept": len(lines) == 2 and lines[0].startswith(DEMO_NAME),
        }
        return ScenarioResult("database recreated -> reused id is a new line", checks)
    finally:
        second.close()


def scenario_rotation_keeps_exactly_once(offline: bool, workdir: Path) -> ScenarioResult:
    env = _build(offline, workdir)
    env.exporter.writer = _LoseReply(env.exporter.writer)
    try:
        rid = _reserve(env).id
        _decide(env, rid)
        _ticks(env)  # written, but the reply is lost: the row stays queued
        rotation = env.sink.rotate()  # `parking-mcp rotate-output` before the retry
        env.hitl.clock.advance(env.settings.admin_retry_max_backoff_s + 1)
        _ticks(env)
        retried = env.store.get(rid)
        later = _reserve(env, "Maria Garcia", plate="KR-77104", day=2).id
        _decide(env, later)
        _ticks(env)
        archived = rotation.archive.read_text().splitlines() if rotation.archive else []
        checks = {
            "old line archived": len(archived) == 1,
            "retry after rotation is 'duplicate'": retried is not None
            and retried.outcome == "duplicate",
            "new file holds only the new approval": len(_lines(env)) == 1
            and _lines(env)[0].startswith("Maria Garcia"),
            "server healthy after rotation": DirectFileWriter(env.sink).check(),
        }
        return ScenarioResult("rotate-output keeps exactly once", checks)
    finally:
        env.close()


SCENARIOS: tuple[Callable[[bool, Path], ScenarioResult], ...] = (
    scenario_approve_writes_one_line,
    scenario_nothing_for_reject_timeout_pending,
    scenario_replay_and_double_dispatch,
    scenario_mcp_outage,
    scenario_crash_after_server_write,
    scenario_injection_names,
    scenario_unauthorized_rejected,
    scenario_concurrent_approvals,
    scenario_exporter_restart,
    scenario_fallback_to_file,
    scenario_lost_hook_healed,
    scenario_database_recreated,
    scenario_rotation_keeps_exactly_once,
)


def run_evaluation(
    *,
    offline: bool = True,
    scenarios: tuple[Callable[[bool, Path], ScenarioResult], ...] = SCENARIOS,
) -> EvalReport:
    report = EvalReport(mode="offline" if offline else "openai")
    for scenario in scenarios:
        with tempfile.TemporaryDirectory(prefix="parking-mcp-eval-") as tmp:
            try:
                result = scenario(offline, Path(tmp))
            except Exception as exc:  # a crash is a failed scenario, not a crashed report
                result = ScenarioResult(
                    scenario.__name__, {"ran without error": False}, f"error: {type(exc).__name__}"
                )
        if not result.detail:
            failed = result.failed_checks
            result.detail = "; ".join(f"FAILED: {c}" for c in failed) or "; ".join(result.checks)
        report.results.append(result)
    return report


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 1000:.1f} ms"


def render_markdown(report: EvalReport) -> str:
    mode = "offline (scripted LLMs)" if report.mode == "offline" else "openai (real LLM)"
    ok_checks, all_checks = report.checks
    lines = [
        "# Stage 3 evaluation report (MCP export of approved reservations)",
        "",
        f"> Generated by `eval/run_mcp_eval.py` at {report.generated_at} (UTC).",
        f"> **Mode: {mode}** · real MCP server app (FastMCP + security middleware) over "
        "`httpx.ASGITransport` · real `ReservationFileSink` in a temp directory · "
        "in-memory SQLite (file SQLite for the concurrency and restart scenarios).",
        "",
        f"**{report.passed}/{len(report.results)} scenarios passed "
        f"({ok_checks}/{all_checks} checks).**",
        "",
        "| Scenario | Result | Checks | Checked |",
        "|---|---|---|---|",
    ]
    for r in report.results:
        ok = sum(r.checks.values())
        lines.append(
            f"| {r.name} | {'pass' if r.passed else 'FAIL'} | {ok}/{len(r.checks)} | {r.detail} |"
        )
    latencies = [v for r in report.results for v in r.latencies_s]
    throughput = report.throughput
    lines += [
        "",
        f"Write latency per reservation through the MCP client (in process: new client, "
        f"`initialize`, `tools/call`, journal + fsync; n={len(latencies)}): "
        f"p50 {_ms(report.latency(0.5))}, p95 {_ms(report.latency(0.95))}"
        + (f", mean {_ms(statistics.fmean(latencies))}." if latencies else "."),
        "",
        "Throughput with 4 concurrent workers: "
        + (f"{throughput:.1f} lines/s." if throughput else "n/a."),
        "",
        "Over TCP (`parking-mcp serve-mcp` in its own process) the numbers differ; see "
        "`tests/test_cross_process.py` for the real-socket path.",
        "",
    ]
    return "\n".join(lines)
