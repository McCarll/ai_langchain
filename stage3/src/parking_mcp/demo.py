"""Single-process end-to-end demo: approval -> MCP server -> reservations file.

customer books (agent 1, stage 1 graph inside the stage 2 HITL graph) -> request
queued -> admin agent (agent 2) prepares the decision -> human confirms ->
``AdminService.decide`` commits -> exporter extension queues the export -> worker tick
-> MCP client (official SDK, Bearer key) -> the *real* MCP server app (FastMCP behind
the security middleware) -> ``ReservationFileSink`` appends the line.

The MCP leg runs in process over ``httpx.ASGITransport`` (no sockets) so the demo
needs no second terminal; ``parking-mcp serve-mcp`` + ``serve-admin`` is the same
code over TCP. ``offline=True`` uses the scripted LLMs of stage 2 (no key).
"""

from __future__ import annotations

import io
import secrets
import sys
import tempfile
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TextIO

import httpx
from langchain_core.language_models import BaseChatModel
from parking_admin.chatbot import engine_of
from parking_admin.demo import THREAD_ID, DemoEnv, admin_script, build_demo_env, demo_settings
from pydantic import SecretStr

from parking_mcp.config import McpSettings
from parking_mcp.exporter import ReservationExporter
from parking_mcp.formatting import parse_line
from parking_mcp.outbox import ExportStore
from parking_mcp.server import create_asgi_app
from parking_mcp.sink import ReservationFileSink
from parking_mcp.wiring import admin_notify
from parking_mcp.writers import McpReservationWriter

Scenario = Literal["approve", "reject", "timeout", "mcp-down"]
SCENARIOS: tuple[Scenario, ...] = ("approve", "reject", "timeout", "mcp-down")
OUTPUT_NAME = "confirmed_reservations.txt"
DEMO_URL = "http://127.0.0.1:8765/mcp"
DEMO_NAME = "John Smith"
DEMO_PLATE = "AB-123-CD"


class InProcessMcpServer:
    """The real MCP server app reachable through ``httpx.ASGITransport``.

    The SDK's session manager can be started once per app instance, so every client
    exchange gets a fresh app around the *same* sink (the file is the shared state,
    exactly like a long-running server). ``down = True`` simulates an outage
    (connection refused).
    """

    def __init__(self, settings: McpSettings, sink: ReservationFileSink) -> None:
        self.settings = settings
        self.sink = sink
        self.down = False
        self.calls = 0

    @staticmethod
    def _refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused (simulated outage)", request=request)

    @asynccontextmanager
    async def http_client(
        self, headers: dict[str, str], timeout: float
    ) -> AsyncIterator[httpx.AsyncClient]:
        self.calls += 1
        if self.down:
            transport: httpx.AsyncBaseTransport = httpx.MockTransport(self._refuse)
            async with httpx.AsyncClient(transport=transport, headers=headers) as client:
                yield client
            return
        server = create_asgi_app(self.settings, self.sink)
        async with (
            server.lifespan(),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.app),
                base_url="http://127.0.0.1:8765",
                headers=headers,
                timeout=timeout,
            ) as client,
        ):
            yield client


def mcp_demo_settings(offline: bool, output_file: Path, **overrides: Any) -> McpSettings:
    """Stage 2 demo settings + a throw-away MCP key and the demo output file."""
    base = demo_settings(offline).model_dump()
    values: dict[str, Any] = {
        **base,
        "mcp_export_mode": "mcp",
        "mcp_server_url": DEMO_URL,
        "mcp_api_key": SecretStr(secrets.token_urlsafe(32)),
        "mcp_api_key_previous": None,
        "mcp_output_file": str(output_file),
        "mcp_fallback_to_file": False,
        "mcp_allowed_hosts": [],
        "mcp_allowed_origins": [],
        "admin_retry_max_backoff_s": 8,
        "mcp_max_send_attempts": 3,
        **overrides,
    }
    if offline:
        return McpSettings(_env_file=None, **values)
    return McpSettings(**values)


@dataclass
class McpDemoEnv:
    hitl: DemoEnv
    settings: McpSettings
    sink: ReservationFileSink
    server: InProcessMcpServer
    store: ExportStore
    exporter: ReservationExporter

    def close(self) -> None:
        self.hitl.close()


def build_mcp_demo_env(
    settings: McpSettings,
    *,
    offline: bool,
    out: TextIO,
    llm_factory: Callable[[McpSettings], BaseChatModel] | None = None,
    sink: ReservationFileSink | None = None,
) -> McpDemoEnv:
    hitl = build_demo_env(settings, offline=offline, out=out, llm_factory=llm_factory)
    try:
        ExportStore.ensure_schema(engine_of(hitl.service.repo))
        sink = sink or ReservationFileSink(settings.output_path)
        server = InProcessMcpServer(settings, sink)
        assert settings.mcp_api_key is not None
        writer = McpReservationWriter(
            settings.mcp_server_url,
            settings.mcp_api_key.get_secret_value(),
            timeout_s=settings.mcp_client_timeout_s,
            http_client_factory=server.http_client,
        )
        store = ExportStore(hitl.service.repo.session_factory)
        exporter = ReservationExporter(
            admin_repo=hitl.admin_repo,
            store=store,
            writer=writer,
            settings=settings,
            clock=hitl.clock,
            notify=admin_notify(hitl.service.notifier),
        )
        hitl.service.extensions.append(exporter)
    except BaseException:
        hitl.close()
        raise
    return McpDemoEnv(hitl, settings, sink, server, store, exporter)


@dataclass
class McpDemoResult:
    scenario: Scenario
    reservation_id: int | None = None
    final_status: str | None = None
    lines: list[str] = field(default_factory=list)
    lines_before_decision: int = 0
    notices: list[str] = field(default_factory=list)
    export_status: str | None = None
    export_outcome: str | None = None
    health_trail: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        if self.scenario == "reject":
            return self.final_status == "rejected" and not self.lines and len(self.notices) == 1
        fields_ok = len(self.lines) == 1 and parse_line(self.lines[0])[:2] == (
            DEMO_NAME,
            DEMO_PLATE,
        )
        common = self.final_status == "approved" and fields_ok and self.export_status == "written"
        if self.scenario == "mcp-down":
            return common and "degraded" in self.health_trail and self.health_trail[-1] == "ok"
        # timeout: "no answer yet" notice first, then the decision notice
        expected_notices = 2 if self.scenario == "timeout" else 1
        return common and self.lines_before_decision == 0 and len(self.notices) == expected_notices


def _user_turns(env: McpDemoEnv) -> tuple[str, ...]:
    if env.hitl.brain is not None:
        return env.hitl.brain.turns
    start = env.hitl.start
    return (
        "I'd like to book a parking space",
        f"My name is {DEMO_NAME}",
        f"Car {DEMO_PLATE}, on {start:%A %d %B %Y} from 09:00 to 17:00",
        "yes",
    )


def _script(scenario: Scenario, rid: int) -> list[str]:
    return [f"approve {rid}"] if scenario == "mcp-down" else admin_script(scenario, rid)


def run_demo(
    scenario: Scenario = "approve",
    *,
    offline: bool = True,
    out: TextIO | None = None,
    output_dir: Path | None = None,
    llm_factory: Callable[[McpSettings], BaseChatModel] | None = None,
) -> McpDemoResult:
    out = out or sys.stdout
    with tempfile.TemporaryDirectory(prefix="parking-mcp-demo-") as tmp:
        directory = output_dir or Path(tmp)
        settings = mcp_demo_settings(offline, directory / OUTPUT_NAME)
        env = build_mcp_demo_env(settings, offline=offline, out=out, llm_factory=llm_factory)
        try:
            return _run(env, scenario, offline, out)
        finally:
            env.close()


class _DemoRun:
    """One scenario of the demo, step by step (printed like a transcript)."""

    def __init__(self, env: McpDemoEnv, scenario: Scenario, out: TextIO) -> None:
        self.env, self.scenario, self.out = env, scenario, out
        self.result = McpDemoResult(scenario)
        self.service = env.hitl.service

    def say(self, text: str) -> None:
        print(text, file=self.out, flush=True)

    def notices(self) -> None:
        found = self.env.hitl.bot.collect_notices(THREAD_ID)
        for notice in found:
            self.say(f"bot> [notice] {notice}")
        self.result.notices += found

    def worker_tick(self, label: str) -> None:
        self.say(f"--- worker tick ({label}) ---")
        self.service.tick_extensions()
        health = self.service.health()["status"]
        self.result.health_trail.append(health)
        rid = self.result.reservation_id
        export = self.env.store.get(rid) if rid else None
        state = "no export row" if export is None else f"export {export.status}"
        if export is not None and export.last_error:
            state += f" ({export.last_error}, attempt {export.attempts})"
        self.say(f"     [{state}; admin /health: {health}]")

    def advance(self, seconds: float) -> None:
        self.env.hitl.clock.advance(seconds)

    def book(self) -> int | None:
        for text in _user_turns(self.env):
            self.say(f"you> {text}")
            reply = self.env.hitl.bot.ask(text, THREAD_ID)
            self.say(f"bot> {reply.text}")
            if reply.awaiting_admin:
                self.result.reservation_id = reply.last_reservation_id
        return self.result.reservation_id

    def before_decision(self) -> None:
        settings = self.env.settings
        if self.scenario == "timeout":
            timeout = settings.admin_decision_timeout_s
            self.say(f"--- {timeout} s pass without an answer from the administrator ---")
            self.advance(timeout + 1)
            self.service.sweep()
            self.notices()
            self.worker_tick("pending request: nothing to export")
        if self.scenario == "mcp-down":
            self.env.server.down = True
            self.say("--- the MCP server is DOWN (connection refused) ---")
        self.result.lines_before_decision = len(self.env.sink.lines())

    def decide(self, rid: int) -> None:
        for admin_text in _script(self.scenario, rid):
            self.say(f"admin> {admin_text}")
            answer = self.service.handle_admin_text(admin_text, sender="console", source="console")
            for line in answer.reply.splitlines():
                self.say(f"[admin agent] {line}")
            self.notices()

    def outage_recovery(self) -> None:
        backoff = self.env.settings.admin_retry_max_backoff_s + 1
        for _ in range(self.env.settings.mcp_max_send_attempts):
            self.advance(backoff)
            self.worker_tick("retry while the server is down")
        self.env.server.down = False
        self.say("--- the MCP server is back ---")
        self.advance(backoff)
        self.worker_tick("retry")
        self.worker_tick("nothing left to do")
        self.notices()

    def summary(self, rid: int) -> None:
        record = self.env.hitl.admin_repo.get(rid)
        self.result.final_status = record.status if record else None
        export = self.env.store.get(rid)
        if export is not None:
            self.result.export_status, self.result.export_outcome = export.status, export.outcome
        self.result.lines = self.env.sink.lines()
        self.say(f"=== final status of request #{rid}: {self.result.final_status} ===")
        _print_outbox(self.env, self.say)
        self.say(f"$ cat {self.env.sink.path.name}")
        for line in self.result.lines or ["(file is empty or absent: nothing was approved)"]:
            self.say(line)


def _run(env: McpDemoEnv, scenario: Scenario, offline: bool, out: TextIO) -> McpDemoResult:
    run = _DemoRun(env, scenario, out)
    run.say(
        f"=== MCP export demo: scenario '{scenario}' ({'offline' if offline else 'OpenAI'}) ==="
    )
    run.say(f"     reservations file: {env.sink.path}")
    rid = run.book()
    if rid is None:
        run.say("The booking was not completed; nothing to escalate.")
        return run.result
    run.say("--- worker: dispatching the approval request ---")
    run.service.dispatch_queued()
    run.before_decision()
    run.decide(rid)
    run.worker_tick("export")
    if scenario == "mcp-down":
        run.outage_recovery()
    run.summary(rid)
    return run.result


def _print_outbox(env: McpDemoEnv, say: Callable[[str], None]) -> None:
    rows = env.store.list_recent(10)
    if not rows:
        say("export outbox: empty")
        return
    say("export outbox: id | status | attempts | outcome | writer")
    for row in rows:
        say(
            f"  #{row.reservation_id} | {row.status} | {row.attempts} | "
            f"{row.outcome or '-'} | {row.writer or '-'}"
        )


def run_all(offline: bool = True) -> dict[str, bool]:
    """Every scenario quietly (tests / CI)."""
    return {s: run_demo(s, offline=offline, out=io.StringIO()).ok for s in SCENARIOS}
